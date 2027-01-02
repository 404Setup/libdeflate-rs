use crate::compress::{
    CompressResult, Compressor, FlushMode, PARALLEL_CHUNK_SIZE, PARALLEL_THRESHOLD,
};
use crate::decompress::{DecompressResult, Decompressor, DecompressorState};
use rayon::prelude::*;
use std::cmp::min;
use std::io::{self, Read, Write};
use std::sync::Mutex;

struct EncoderWorker<'a> {
    pool: &'a Mutex<Vec<Compressor>>,
    comp: Option<Compressor>,
}

impl Drop for EncoderWorker<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking()
            && let Some(c) = self.comp.take()
            && let Ok(mut guard) = self.pool.lock()
        {
            guard.push(c);
        }
    }
}

fn compress_chunk_into(
    compressor: &mut Compressor,
    chunk: &[u8],
    output: &mut Vec<u8>,
    mode: FlushMode,
) -> io::Result<()> {
    let mut bound = Compressor::deflate_compress_bound(chunk.len());
    if mode != FlushMode::Finish {
        bound = bound.saturating_add(5);
    }
    output.clear();
    if output.capacity() < bound {
        output
            .try_reserve_exact(bound)
            .map_err(io::Error::other)?;
    }

    let out_uninit = &mut output.spare_capacity_mut()[..bound];
    let (res, size, _) = compressor.compress(chunk, out_uninit, mode);
    if res == CompressResult::Success {
        assert!(size <= bound);
        // SAFETY: compression succeeded and initialized the first `size` bytes.
        unsafe {
            output.set_len(size);
        }
        Ok(())
    } else {
        Err(io::Error::other("Compression failed"))
    }
}

/// A streaming encoder that compresses data using the DEFLATE algorithm.
///
/// # Warning
///
/// If the encoder is dropped without calling [`finish()`](Self::finish), the internal buffer will be
/// flushed, but any I/O errors that occur during this process will be silently ignored.
/// To ensure data integrity and handle errors, always call `finish()` explicitly.
/// An error while compressing or writing a buffered block makes the encoder unusable.
pub struct DeflateEncoder<W: Write + Send> {
    writer: Option<W>,
    buffer: Vec<u8>,
    buffer_size: usize,
    level: usize,
    compressors: Mutex<Vec<Compressor>>,
    output_buffers: Vec<Vec<u8>>,
    failed: bool,
}

impl<W: Write + Send> DeflateEncoder<W> {
    pub fn new(writer: W, level: usize) -> Self {
        Self {
            writer: Some(writer),
            buffer: Vec::with_capacity(1024 * 1024),
            buffer_size: 1024 * 1024,
            level,
            compressors: Mutex::new(Vec::new()),
            output_buffers: Vec::new(),
            failed: false,
        }
    }

    /// Limits buffered input bytes. A size of zero is treated as one byte.
    pub fn with_buffer_size(mut self, size: usize) -> Self {
        let target = size.max(1);
        self.buffer_size = target;
        // Shrink unused default allocation without eagerly allocating for huge requested limits.
        if self.buffer.is_empty() && target < self.buffer.capacity() {
            self.buffer = Vec::with_capacity(target);
        }
        self
    }

    fn flush_buffer_parallel(
        &mut self,
        final_block: bool,
        chunk_size: usize,
        buffer_len: usize,
    ) -> io::Result<()> {
        let num_chunks = buffer_len.div_ceil(chunk_size);

        if self.output_buffers.len() < num_chunks {
            self.output_buffers
                .try_reserve(num_chunks - self.output_buffers.len())
                .map_err(io::Error::other)?;
            let bound = Compressor::deflate_compress_bound(chunk_size).saturating_add(5);
            while self.output_buffers.len() < num_chunks {
                let mut buf = Vec::new();
                buf.try_reserve_exact(bound).map_err(io::Error::other)?;
                self.output_buffers.push(buf);
            }
        }

        let level = self.level;
        let pool = &self.compressors;
        self.buffer
            .par_chunks(chunk_size)
            .zip(self.output_buffers[..num_chunks].par_iter_mut())
            .enumerate()
            .try_for_each_init(
                || {
                    let comp = pool
                        .lock()
                        .ok()
                        .and_then(|mut g| g.pop())
                        .unwrap_or_else(|| Compressor::new(level));
                    EncoderWorker {
                        pool,
                        comp: Some(comp),
                    }
                },
                |worker, (i, (chunk, output))| -> io::Result<()> {
                    let mode = if final_block && i == num_chunks - 1 {
                        FlushMode::Finish
                    } else {
                        FlushMode::Sync
                    };
                    compress_chunk_into(worker.comp.as_mut().unwrap(), chunk, output, mode)
                },
            )?;

        if let Some(writer) = &mut self.writer {
            for output in self.output_buffers.iter().take(num_chunks) {
                writer.write_all(output)?;
            }
        }
        Ok(())
    }

    fn flush_buffer_stored(&mut self, final_block: bool) -> io::Result<()> {
        if let Some(writer) = &mut self.writer {
            let num_blocks = self.buffer.len().div_ceil(u16::MAX as usize).max(1);
            for i in 0..num_blocks {
                let start = i * u16::MAX as usize;
                let end = min(start + u16::MAX as usize, self.buffer.len());
                let len = (end - start) as u16;
                let [lo, hi] = len.to_le_bytes();
                let header = [(final_block && i + 1 == num_blocks) as u8, lo, hi, !lo, !hi];
                writer.write_all(&header)?;
                writer.write_all(&self.buffer[start..end])?;
            }
        }
        Ok(())
    }

    fn flush_buffer_sequential(&mut self, final_block: bool) -> io::Result<()> {
        if self.output_buffers.is_empty() {
            self.output_buffers.push(Vec::new());
        }

        let mut comp = self
            .compressors
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| Compressor::new(self.level));

        let mode = if final_block {
            FlushMode::Finish
        } else {
            FlushMode::Sync
        };
        let res = compress_chunk_into(&mut comp, &self.buffer, &mut self.output_buffers[0], mode);
        self.compressors
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .push(comp);
        res?;
        if let Some(writer) = &mut self.writer {
            writer.write_all(&self.output_buffers[0])?;
        }
        Ok(())
    }

    fn flush_buffer(&mut self, final_block: bool) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("encoder failed during an earlier write"));
        }
        if self.buffer.is_empty() && !final_block {
            return Ok(());
        }

        let buffer_len = self.buffer.len();

        // A partial write cannot be replayed without corrupting the stream.
        self.failed = true;
        if self.level == 0 {
            // Stored blocks can be written directly without compressors or output buffers.
            self.flush_buffer_stored(final_block)?;
        } else if buffer_len >= PARALLEL_THRESHOLD {
            self.flush_buffer_parallel(final_block, PARALLEL_CHUNK_SIZE, buffer_len)?;
        } else {
            self.flush_buffer_sequential(final_block)?;
        }

        self.buffer.clear();
        self.failed = false;
        Ok(())
    }

    /// Flushes the internal buffer, finishes the compression stream, and returns the underlying writer.
    ///
    /// This method must be called to complete the compression process and handle any potential I/O errors.
    /// If this method is not called, the `Drop` implementation will attempt to finish the stream,
    /// but will silently ignore any errors.
    pub fn finish(mut self) -> io::Result<W> {
        self.flush_buffer(true)?;
        self.writer
            .take()
            .ok_or_else(|| io::Error::other("encoder already finished"))
    }
}

impl<W: Write + Send> Write for DeflateEncoder<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::Error::other("encoder failed during an earlier write"));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        if self.buffer.len() >= self.buffer_size {
            self.flush_buffer(false)?;
        }
        let count = buf.len().min(self.buffer_size - self.buffer.len());
        self.buffer.extend_from_slice(&buf[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_buffer(false)?;
        if let Some(writer) = &mut self.writer {
            writer.flush()?;
        }
        Ok(())
    }
}

impl<W: Write + Send> Drop for DeflateEncoder<W> {
    fn drop(&mut self) {
        if self.writer.is_some() && !self.failed && !std::thread::panicking() {
            let _ = self.flush_buffer(true);
        }
    }
}

pub struct DeflateDecoder<R: Read> {
    inner: R,
    decompressor: Decompressor,
    input_buffer: Vec<u8>,
    input_pos: usize,
    input_cap: usize,
    window: Vec<u8>,
    read_pos: usize,
    write_pos: usize,
    done: bool,
    failed: bool,
}

impl<R: Read> DeflateDecoder<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            decompressor: Decompressor::new(),
            input_buffer: vec![0; 32 * 1024],
            input_pos: 0,
            input_cap: 0,
            // 128 KiB window yields up to 96 KiB per shift instead of 32 KiB.
            window: vec![0; 128 * 1024],
            read_pos: 0,
            write_pos: 0,
            done: false,
            failed: false,
        }
    }
}

impl<R: Read> Read for DeflateDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "deflate decompression failed",
            ));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.read_pos < self.write_pos {
                let count = min(buf.len(), self.write_pos - self.read_pos);
                buf[..count].copy_from_slice(&self.window[self.read_pos..self.read_pos + count]);
                self.read_pos += count;
                return Ok(count);
            }
            if self.done {
                return Ok(0);
            }

            // Preserve the DEFLATE history and make room for a full match.
            if self.window.len() - self.write_pos < crate::common::DEFLATE_MAX_MATCH_LEN {
                let shift = self.write_pos - 32 * 1024;
                self.window.copy_within(shift..self.write_pos, 0);
                self.write_pos -= shift;
                self.read_pos -= shift;
            }

            // Buffered bits may still produce output after all input bytes were consumed.
            let (res, consumed, _) = self.decompressor.decompress_streaming(
                &self.input_buffer[self.input_pos..self.input_cap],
                &mut self.window,
                &mut self.write_pos,
            );
            self.input_pos += consumed;
            if res == DecompressResult::BadData {
                self.failed = true;
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "deflate decompression failed",
                ));
            }
            if res == DecompressResult::InsufficientSpace && self.read_pos == self.write_pos {
                self.failed = true;
                return Err(io::Error::other("deflate output window full"));
            }
            self.done = self.decompressor.state == DecompressorState::Done;
            if self.read_pos < self.write_pos || self.done {
                continue;
            }

            if self.input_pos > 0 {
                self.input_buffer
                    .copy_within(self.input_pos..self.input_cap, 0);
                self.input_cap -= self.input_pos;
                self.input_pos = 0;
            }
            if self.input_cap == self.input_buffer.len() {
                if self.input_buffer.len() >= 1024 * 1024 {
                    self.failed = true;
                    return Err(io::Error::other("input buffer full"));
                }
                self.input_buffer.resize(self.input_buffer.len() * 2, 0);
            }
            let n = self.inner.read(&mut self.input_buffer[self.input_cap..])?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF",
                ));
            }
            self.input_cap += n;
        }
    }
}
