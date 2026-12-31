pub mod bitstream;

mod block_split;
mod encode;
mod huffman_comp;
mod matchfinder;
mod seq_writer;
mod tables;

pub use self::tables::{
    MAX_LITLEN_CODEWORD_LEN, MAX_OFFSET_CODEWORD_LEN, MAX_PRE_CODEWORD_LEN,
};

use self::bitstream::Bitstream;
use self::block_split::BlockSplitStats;
use self::matchfinder::{BtMatchFinder, HtMatchFinder, MatchFinder, MatchFinderTrait};
use self::seq_writer::Sequence;
use self::tables::{
    LENGTH_WRITE_TABLE, OFFSET_BASE_TABLE, OFFSET_EXTRA_BITS_TABLE, static_tables,
};
use crate::common::*;
use rayon::prelude::*;
use std::io;
use std::mem::MaybeUninit;

#[derive(Debug, PartialEq, Eq)]
#[must_use = "Compression result must be checked to ensure data integrity"]
pub enum CompressResult {
    Success,
    InsufficientSpace,
    InternalError,
}

enum MatchFinderEnum {
    Chain(MatchFinder),
    Table(HtMatchFinder),
    Bt(BtMatchFinder),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FlushMode {
    None,
    Sync,
    Finish,
}

pub(crate) const PARALLEL_CHUNK_SIZE: usize = 256 * 1024;
pub(crate) const PARALLEL_THRESHOLD: usize = 384 * 1024;

struct PooledWorker<'a> {
    pool: &'a std::sync::Mutex<Vec<Compressor>>,
    worker: Option<Compressor>,
}

impl Drop for PooledWorker<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking()
            && let Some(w) = self.worker.take()
            && let Ok(mut guard) = self.pool.lock()
        {
            guard.push(w);
        }
    }
}

pub struct Compressor {
    pub compression_level: usize,
    pub max_search_depth: usize,
    pub nice_match_length: usize,
    pub litlen_freqs: [u32; DEFLATE_NUM_LITLEN_SYMS],
    pub offset_freqs: [u32; DEFLATE_NUM_OFFSET_SYMS],
    pub litlen_codewords: [u32; DEFLATE_NUM_LITLEN_SYMS],
    pub litlen_lens: [u8; DEFLATE_NUM_LITLEN_SYMS],
    pub offset_codewords: [u32; DEFLATE_NUM_OFFSET_SYMS],
    pub offset_lens: [u8; DEFLATE_NUM_OFFSET_SYMS],

    pub litlen_table: [u64; DEFLATE_NUM_LITLEN_SYMS],
    pub offset_table: [u64; DEFLATE_NUM_OFFSET_SYMS],
    pub match_len_table: [u64; DEFLATE_MAX_MATCH_LEN + 1],

    pub literal_costs: [u32; 256],
    pub length_costs: [u32; DEFLATE_MAX_MATCH_LEN + 1],
    pub offset_slot_costs: [u32; 32],

    mf: Option<MatchFinderEnum>,
    sequences: Vec<Sequence>,
    dp_costs: Vec<u32>,
    dp_path: Vec<u32>,
    split_stats: BlockSplitStats,
    path_nodes: Vec<(u16, u16)>,
    match_cache: Vec<u32>,
    match_offsets: Vec<u32>,
    worker_pool: std::sync::Mutex<Vec<Compressor>>,
    output_buffers: Vec<Vec<u8>>,
}

impl Compressor {
    pub fn new(level: usize) -> Self {
        let mut c = Self {
            compression_level: level,
            max_search_depth: 0,
            nice_match_length: 0,
            litlen_freqs: [0; DEFLATE_NUM_LITLEN_SYMS],
            offset_freqs: [0; DEFLATE_NUM_OFFSET_SYMS],
            litlen_codewords: [0; DEFLATE_NUM_LITLEN_SYMS],
            litlen_lens: [0; DEFLATE_NUM_LITLEN_SYMS],
            offset_codewords: [0; DEFLATE_NUM_OFFSET_SYMS],
            offset_lens: [0; DEFLATE_NUM_OFFSET_SYMS],
            litlen_table: [0; DEFLATE_NUM_LITLEN_SYMS],
            offset_table: [0; DEFLATE_NUM_OFFSET_SYMS],
            match_len_table: [0; DEFLATE_MAX_MATCH_LEN + 1],
            literal_costs: [0; 256],
            length_costs: [0; DEFLATE_MAX_MATCH_LEN + 1],
            offset_slot_costs: [0; 32],
            mf: if level == 0 {
                None
            } else if level == 1 {
                Some(MatchFinderEnum::Table(HtMatchFinder::new()))
            } else if level >= 10 {
                Some(MatchFinderEnum::Bt(BtMatchFinder::new()))
            } else {
                Some(MatchFinderEnum::Chain(MatchFinder::new()))
            },
            // Allocate sequence and DP scratch buffers lazily so small inputs avoid multi-MB churn.
            sequences: Vec::new(),
            dp_costs: Vec::new(),
            dp_path: Vec::new(),
            split_stats: BlockSplitStats::new(),
            path_nodes: Vec::new(),
            match_cache: Vec::new(),
            match_offsets: Vec::new(),
            worker_pool: std::sync::Mutex::new(Vec::new()),
            output_buffers: Vec::new(),
        };
        c.init_params();
        c
    }

    fn update_huffman_tables(&mut self) {
        for i in 0..DEFLATE_NUM_LITLEN_SYMS {
            self.litlen_table[i] =
                (self.litlen_codewords[i] as u64) | ((self.litlen_lens[i] as u64) << 32);
        }
        for i in 0..DEFLATE_NUM_OFFSET_SYMS {
            let mut entry =
                (self.offset_codewords[i] as u64) | ((self.offset_lens[i] as u64) << 32);
            if i < 30 {
                entry |= (OFFSET_EXTRA_BITS_TABLE[i] as u64) << 40;
                entry |= (OFFSET_BASE_TABLE[i] as u64) << 48;
            }
            self.offset_table[i] = entry;
        }

        for (len, dst) in self
            .match_len_table
            .iter_mut()
            .enumerate()
            .skip(3)
            .take(DEFLATE_MAX_MATCH_LEN - 2)
        {
            let len_info = LENGTH_WRITE_TABLE[len];
            let slot = (len_info >> 24) as usize;
            let extra = (len_info >> 16) as u8;
            let base = len_info as u16;

            let huff_entry = self.litlen_table[257 + slot];
            let code = huff_entry as u16;
            let huff_len = (huff_entry >> 32) as u8;

            let diff = (len as u32).wrapping_sub(base as u32);
            let total_len = huff_len as u32 + extra as u32;
            let val = (code as u32) | (diff << huff_len);

            *dst = (val as u64) | ((total_len as u64) << 32);
        }
    }

    fn init_params(&mut self) {
        let (max_depth, nice_len) = match self.compression_level {
            0 => (0, 0),
            1 => (2, 32),
            2 => (6, 10),
            3 => (12, 14),
            4 | 5 => (16, 30),
            6 => (35, 65),
            7 => (100, 130),
            8 => (300, 258),
            9 => (600, 258),
            10 => (35, 75),
            11 => (100, 150),
            _ => (300, 258),
        };
        self.max_search_depth = max_depth;
        self.nice_match_length = nice_len;
    }

    fn compress_loop<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        bs: &mut Bitstream,
        flush_mode: FlushMode,
    ) -> (CompressResult, usize, u32) {
        let mut in_idx = 0;
        mf.prepare(input.len());

        while in_idx < input.len() {
            let processed = if self.compression_level >= 10 {
                self.compress_near_optimal_block(
                    mf,
                    input,
                    in_idx,
                    bs,
                    flush_mode == FlushMode::Finish,
                )
            } else {
                let lazy_depth = if self.compression_level >= 8 {
                    2
                } else if self.compression_level >= 5 {
                    1
                } else {
                    0
                };
                self.compress_greedy_block(
                    mf,
                    input,
                    in_idx,
                    bs,
                    lazy_depth,
                    flush_mode == FlushMode::Finish,
                )
            };

            if processed == 0 {
                mf.advance(input.len());
                return (CompressResult::InsufficientSpace, 0, 0);
            }
            in_idx += processed;
        }

        if in_idx == 0 && flush_mode == FlushMode::Finish && (!bs.write_bits(3, 3) || !bs.write_bits(0, 7)) {
            mf.advance(input.len());
            return (CompressResult::InsufficientSpace, 0, 0);
        }

        if flush_mode == FlushMode::Sync {
            if !bs.write_bits(0, 3) || !bs.flush().0 || bs.output.len().saturating_sub(bs.out_idx) < 4 {
                mf.advance(input.len());
                return (CompressResult::InsufficientSpace, 0, 0);
            }
            bs.output[bs.out_idx].write(0);
            bs.output[bs.out_idx + 1].write(0);
            bs.output[bs.out_idx + 2].write(0xFF);
            bs.output[bs.out_idx + 3].write(0xFF);
            bs.out_idx += 4;
        }

        let (res, valid_bits) = bs.flush();
        if !res {
            mf.advance(input.len());
            return (CompressResult::InsufficientSpace, 0, 0);
        }

        mf.advance(input.len());
        (CompressResult::Success, bs.out_idx, valid_bits)
    }

    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        flush_mode: FlushMode,
    ) -> (CompressResult, usize, u32) {
        // Stored blocks only copy bytes; parallel staging adds allocations and another copy.
        if self.compression_level == 0 {
            return self.compress_uncompressed(input, output, flush_mode);
        }

        if input.len() >= PARALLEL_THRESHOLD {
            use std::sync::atomic::{AtomicU32, Ordering};

            let chunk_size = PARALLEL_CHUNK_SIZE;
            let num_chunks = input.len().div_ceil(chunk_size);
            if output.len() < (num_chunks - 1) * 5 {
                return (CompressResult::InsufficientSpace, 0, 0);
            }
            let chunk_bound = Self::deflate_compress_bound(chunk_size).saturating_add(5);
            if self.output_buffers.len() < num_chunks {
                if self
                    .output_buffers
                    .try_reserve(num_chunks - self.output_buffers.len())
                    .is_err()
                {
                    return (CompressResult::InsufficientSpace, 0, 0);
                }
                while self.output_buffers.len() < num_chunks {
                    let mut buf = Vec::new();
                    if buf.try_reserve_exact(chunk_bound).is_err() {
                        return (CompressResult::InsufficientSpace, 0, 0);
                    }
                    self.output_buffers.push(buf);
                }
            }

            let level = self.compression_level;
            let pool = &self.worker_pool;
            let last_valid_bits = AtomicU32::new(0);

            let par_res: io::Result<()> = input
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
                        PooledWorker {
                            pool,
                            worker: Some(comp),
                        }
                    },
                    |pooled, (i, (chunk, buf))| -> io::Result<()> {
                        let compressor = pooled.worker.as_mut().unwrap();
                        let is_last = i == num_chunks - 1;
                        let mode = if is_last { flush_mode } else { FlushMode::Sync };

                        let bound = Self::deflate_compress_bound(chunk.len()).saturating_add(5);
                        buf.clear();
                        if buf.capacity() < bound {
                            buf.try_reserve_exact(bound).map_err(io::Error::other)?;
                        }

                        let buf_uninit = &mut buf.spare_capacity_mut()[..bound];
                        let (res, size, valid_bits) = compressor.compress(chunk, buf_uninit, mode);
                        if res == CompressResult::Success {
                            assert!(size <= bound);
                            // SAFETY: successful compression initialized the first `size` bytes.
                            unsafe { buf.set_len(size) };
                            if is_last {
                                last_valid_bits.store(valid_bits, Ordering::Relaxed);
                            }
                            Ok(())
                        } else {
                            Err(io::Error::other("Compression failed"))
                        }
                    },
                );

            if par_res.is_err() {
                return (CompressResult::InsufficientSpace, 0, 0);
            }

            let mut out_idx = 0;
            for data in self.output_buffers.iter().take(num_chunks) {
                if data.len() > output.len() - out_idx {
                    return (CompressResult::InsufficientSpace, 0, 0);
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        output.as_mut_ptr().add(out_idx) as *mut u8,
                        data.len(),
                    );
                }
                out_idx += data.len();
            }
            return (
                CompressResult::Success,
                out_idx,
                last_valid_bits.into_inner(),
            );
        }

        let mut bs = Bitstream::new(output);
        let mut mf_enum = match self.mf.take() {
            Some(mf) => mf,
            None => return (CompressResult::InternalError, 0, 0),
        };

        let res = match &mut mf_enum {
            MatchFinderEnum::Chain(mf) => self.compress_loop(mf, input, &mut bs, flush_mode),
            MatchFinderEnum::Table(mf) => self.compress_loop(mf, input, &mut bs, flush_mode),
            MatchFinderEnum::Bt(mf) => self.compress_loop(mf, input, &mut bs, flush_mode),
        };

        self.mf = Some(mf_enum);
        res
    }

    fn compress_to_size_loop<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        _final_block: bool,
    ) -> usize {
        let mut in_idx = 0;
        let mut total_bits = 0;
        mf.prepare(input.len());

        while in_idx < input.len() {
            let (processed, bits) = if self.compression_level < 2 {
                self.calculate_block_size_fast(mf, input, in_idx, total_bits)
            } else if self.compression_level >= 10 {
                self.calculate_block_size_near_optimal(mf, input, in_idx, total_bits)
            } else {
                self.calculate_block_size_greedy_lazy(mf, input, in_idx, total_bits)
            };

            in_idx += processed;
            total_bits += bits;
        }

        mf.advance(input.len());
        total_bits
    }

    pub fn compress_to_size(&mut self, input: &[u8], final_block: bool) -> (CompressResult, usize) {
        if self.compression_level == 0 {
            let num_blocks = input.len() / 65535
                + usize::from(!input.len().is_multiple_of(65535) || (input.is_empty() && final_block));
            return (CompressResult::Success, input.len() + num_blocks * 5);
        }
        if input.is_empty() {
            return (CompressResult::Success, if final_block { 2 } else { 0 });
        }

        let mut mf_enum = match self.mf.take() {
            Some(mf) => mf,
            None => return (CompressResult::InternalError, 0),
        };

        let res = if input.len() >= PARALLEL_THRESHOLD {
            let chunks: Vec<&[u8]> = input.chunks(PARALLEL_CHUNK_SIZE).collect();
            let last_idx = chunks.len() - 1;
            let mut total_bytes = 0usize;
            for (i, chunk) in chunks.into_iter().enumerate() {
                match &mut mf_enum {
                    MatchFinderEnum::Chain(mf) => mf.reset(),
                    MatchFinderEnum::Table(mf) => mf.reset(),
                    MatchFinderEnum::Bt(mf) => mf.reset(),
                }
                let chunk_bits = match &mut mf_enum {
                    MatchFinderEnum::Chain(mf) => self.compress_to_size_loop(mf, chunk, i == last_idx && final_block),
                    MatchFinderEnum::Table(mf) => self.compress_to_size_loop(mf, chunk, i == last_idx && final_block),
                    MatchFinderEnum::Bt(mf) => self.compress_to_size_loop(mf, chunk, i == last_idx && final_block),
                };
                if i < last_idx {
                    // Non-final parallel chunks end with FlushMode::Sync (3-bit header + align + 00 00 FF FF).
                    total_bytes += (chunk_bits + 3).div_ceil(8) + 4;
                } else {
                    total_bytes += chunk_bits.div_ceil(8);
                }
            }
            match &mut mf_enum {
                MatchFinderEnum::Chain(mf) => mf.reset(),
                MatchFinderEnum::Table(mf) => mf.reset(),
                MatchFinderEnum::Bt(mf) => mf.reset(),
            }
            total_bytes
        } else {
            let total_bits = match &mut mf_enum {
                MatchFinderEnum::Chain(mf) => self.compress_to_size_loop(mf, input, final_block),
                MatchFinderEnum::Table(mf) => self.compress_to_size_loop(mf, input, final_block),
                MatchFinderEnum::Bt(mf) => self.compress_to_size_loop(mf, input, final_block),
            };
            total_bits.div_ceil(8)
        };

        self.mf = Some(mf_enum);
        (CompressResult::Success, res)
    }

    fn load_static_huffman_codes(&mut self) {
        let tables = static_tables();
        self.litlen_lens.copy_from_slice(&tables.litlen_lens);
        self.offset_lens.copy_from_slice(&tables.offset_lens);
        self.litlen_table.copy_from_slice(&tables.litlen_table);
        self.offset_table.copy_from_slice(&tables.offset_table);
        self.match_len_table
            .copy_from_slice(&tables.match_len_table);
    }

    fn update_costs(&mut self) {
        // Assign maximum codeword length to symbols unseen in pass 1 so DP never treats them as free.
        for lit in 0..256 {
            let huff_len = self.litlen_lens[lit];
            self.literal_costs[lit] = if huff_len == 0 {
                MAX_LITLEN_CODEWORD_LEN as u32
            } else {
                huff_len as u32
            };
        }
        for len in 3..=DEFLATE_MAX_MATCH_LEN {
            let len_info = LENGTH_WRITE_TABLE[len];
            let len_slot = (len_info >> 24) as usize;
            let len_extra_bits = (len_info >> 16) & 0xFF;

            let huff_len = self.litlen_lens[257 + len_slot];
            let sym_cost = if huff_len == 0 {
                MAX_LITLEN_CODEWORD_LEN as u32
            } else {
                huff_len as u32
            };
            self.length_costs[len] = sym_cost + len_extra_bits;
        }
        for slot in 0..30 {
            let extra_bits = OFFSET_EXTRA_BITS_TABLE[slot] as u32;
            let huff_len = self.offset_lens[slot];
            let sym_cost = if huff_len == 0 {
                MAX_OFFSET_CODEWORD_LEN as u32
            } else {
                huff_len as u32
            };
            self.offset_slot_costs[slot] = sym_cost + extra_bits;
        }
    }

    pub fn deflate_compress_bound(size: usize) -> usize {
        let max_blocks = size.saturating_add(8191) / 8192;
        let bound = size.saturating_add(14usize.saturating_mul(max_blocks));
        if bound < 30 { 30 } else { bound }
    }

    pub fn zlib_compress_bound(size: usize) -> usize {
        ZLIB_MIN_OVERHEAD.saturating_add(Self::deflate_compress_bound(size))
    }

    pub fn gzip_compress_bound(size: usize) -> usize {
        GZIP_MIN_OVERHEAD.saturating_add(Self::deflate_compress_bound(size))
    }

    pub fn compress_zlib(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (CompressResult, usize) {
        if output.len() < ZLIB_MIN_OVERHEAD {
            return (CompressResult::InsufficientSpace, 0);
        }
        let mut hdr = (ZLIB_CM_DEFLATE as u16) << 8;
        hdr |= (ZLIB_CINFO_32K_WINDOW as u16) << 12;
        let level_hint = if self.compression_level < 2 {
            ZLIB_FASTEST_COMPRESSION
        } else if self.compression_level < 6 {
            ZLIB_FAST_COMPRESSION
        } else if self.compression_level < 8 {
            ZLIB_DEFAULT_COMPRESSION
        } else {
            ZLIB_SLOWEST_COMPRESSION
        };
        hdr |= (level_hint as u16) << 6;
        hdr |= 31 - (hdr % 31);
        unsafe {
            std::ptr::copy_nonoverlapping(
                hdr.to_be_bytes().as_ptr(),
                output.as_mut_ptr() as *mut u8,
                2,
            );
        }

        let out_len = output.len();
        let ((res, deflate_size, _), adler) = if input.len() >= PARALLEL_CHUNK_SIZE {
            rayon::join(
                || {
                    self.compress(
                        input,
                        &mut output[2..out_len - ZLIB_FOOTER_SIZE],
                        FlushMode::Finish,
                    )
                },
                || crate::adler32::adler32(1, input),
            )
        } else {
            let r = self.compress(
                input,
                &mut output[2..out_len - ZLIB_FOOTER_SIZE],
                FlushMode::Finish,
            );
            let a = if r.0 == CompressResult::Success {
                crate::adler32::adler32(1, input)
            } else {
                0
            };
            (r, a)
        };
        if res != CompressResult::Success {
            return (res, 0);
        }

        let out_idx = 2 + deflate_size;
        unsafe {
            std::ptr::copy_nonoverlapping(
                adler.to_be_bytes().as_ptr(),
                output.as_mut_ptr().add(out_idx) as *mut u8,
                4,
            );
        }
        (CompressResult::Success, out_idx + 4)
    }

    pub fn compress_gzip(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (CompressResult, usize) {
        if output.len() < GZIP_MIN_OVERHEAD {
            return (CompressResult::InsufficientSpace, 0);
        }
        output[0].write(GZIP_ID1);
        output[1].write(GZIP_ID2);
        output[2].write(GZIP_CM_DEFLATE);
        output[3].write(0);
        unsafe {
            std::ptr::copy_nonoverlapping(
                GZIP_MTIME_UNAVAILABLE.to_le_bytes().as_ptr(),
                output.as_mut_ptr().add(4) as *mut u8,
                4,
            );
        }
        let mut xfl = 0u8;
        if self.compression_level < 2 {
            xfl |= GZIP_XFL_FASTEST_COMPRESSION;
        } else if self.compression_level >= 8 {
            xfl |= GZIP_XFL_SLOWEST_COMPRESSION;
        }
        output[8].write(xfl);
        output[9].write(GZIP_OS_UNKNOWN);

        let out_len = output.len();
        let ((res, deflate_size, _), crc) = if input.len() >= PARALLEL_CHUNK_SIZE {
            rayon::join(
                || {
                    self.compress(
                        input,
                        &mut output[10..out_len - GZIP_FOOTER_SIZE],
                        FlushMode::Finish,
                    )
                },
                || crate::crc32::crc32(0, input),
            )
        } else {
            let r = self.compress(
                input,
                &mut output[10..out_len - GZIP_FOOTER_SIZE],
                FlushMode::Finish,
            );
            let c = if r.0 == CompressResult::Success {
                crate::crc32::crc32(0, input)
            } else {
                0
            };
            (r, c)
        };
        if res != CompressResult::Success {
            return (res, 0);
        }

        let mut out_idx = 10 + deflate_size;
        unsafe {
            std::ptr::copy_nonoverlapping(
                crc.to_le_bytes().as_ptr(),
                output.as_mut_ptr().add(out_idx) as *mut u8,
                4,
            );
            out_idx += 4;
            std::ptr::copy_nonoverlapping(
                (input.len() as u32).to_le_bytes().as_ptr(),
                output.as_mut_ptr().add(out_idx) as *mut u8,
                4,
            );
        }
        (CompressResult::Success, out_idx + 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompress::{DecompressResult, Decompressor};

    #[test]
    fn test_compressor_missing_mf() {
        let mut compressor = Compressor::new(6);
        compressor.mf = None;

        let input = b"hello world";
        let mut output = [MaybeUninit::uninit(); 100];

        let (res, _, _) = compressor.compress(input, &mut output, FlushMode::Finish);
        assert_eq!(res, CompressResult::InternalError);

        let (res, _) = compressor.compress_to_size(input, true);
        assert_eq!(res, CompressResult::InternalError);
    }

    #[test]
    fn test_compress_to_size_large_input() {
        let size = 100 * 1024;
        let input: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();

        for level in [1, 6, 10] {
            let mut compressor = Compressor::new(level);
            let (res, calc_size) = compressor.compress_to_size(&input, true);
            assert_eq!(res, CompressResult::Success);
            assert!(calc_size > 0);

            let bound = Compressor::deflate_compress_bound(size);
            assert!(calc_size <= bound);
        }
    }

    #[test]
    fn test_compress_to_size_different_levels() {
        let input = b"abcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";

        for level in [1, 6, 10] {
            let mut compressor = Compressor::new(level);
            let (res, size) = compressor.compress_to_size(input, true);
            assert_eq!(res, CompressResult::Success);
            assert!(size > 0 && size < input.len());
        }

        let mut compressor_6 = Compressor::new(6);
        let non_repetitive: Vec<u8> = (0..100).map(|i| i as u8).collect();
        let (res_nr, size_nr) = compressor_6.compress_to_size(&non_repetitive, true);
        assert_eq!(res_nr, CompressResult::Success);
        assert!(size_nr > 0);
    }

    #[test]
    fn test_compress_to_size_level_0() {
        let mut compressor = Compressor::new(0);

        let (res, size) = compressor.compress_to_size(b"", true);
        assert_eq!(res, CompressResult::Success);
        assert_eq!(size, 5);

        let (res, size) = compressor.compress_to_size(b"", false);
        assert_eq!(res, CompressResult::Success);
        assert_eq!(size, 0);

        let input = vec![0; 100];
        let (res, size) = compressor.compress_to_size(&input, true);
        assert_eq!(res, CompressResult::Success);
        assert_eq!(size, 105);

        let input = vec![0; 65535];
        let (res, size) = compressor.compress_to_size(&input, true);
        assert_eq!(res, CompressResult::Success);
        assert_eq!(size, 65535 + 5);

        let (res, size) = compressor.compress_to_size(&input, false);
        assert_eq!(res, CompressResult::Success);
        assert_eq!(size, 65535 + 5);

        let input = vec![0; 65536];
        let (res, size) = compressor.compress_to_size(&input, true);
        assert_eq!(res, CompressResult::Success);
        assert_eq!(size, 65536 + 10);
    }

    #[test]
    fn test_near_optimal_beats_greedy_and_handles_unseen_symbols() {
        // Repeating variable-length phrases expose blind nice_match_length DP skips.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let words: [&[u8]; 8] = [
            b"the quick brown fox ",
            b"jumps over the lazy ",
            b"libdeflate rust port ",
            b"compression benchmark ",
            b"huffman coding table ",
            b"matchfinder hash chain ",
            b"streaming decoder loop ",
            b"vectorized simd kernel ",
        ];
        let mut text = Vec::with_capacity(128 * 1024);
        while text.len() < 128 * 1024 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let w = words[(s as usize) % words.len()];
            let n = w.len().min(128 * 1024 - text.len());
            text.extend_from_slice(&w[..n]);
        }

        let bound = Compressor::deflate_compress_bound(text.len());
        let mut out6 = vec![MaybeUninit::uninit(); bound];
        let mut out10 = vec![MaybeUninit::uninit(); bound];
        let mut c6 = Compressor::new(6);
        let mut c10 = Compressor::new(10);

        let (r6, s6, _) = c6.compress(&text, &mut out6, FlushMode::Finish);
        let (r10, s10, _) = c10.compress(&text, &mut out10, FlushMode::Finish);
        assert_eq!(r6, CompressResult::Success);
        assert_eq!(r10, CompressResult::Success);
        assert!(
            s10 < s6,
            "expected level 10 ({s10} bytes) < level 6 ({s6} bytes)"
        );

        let compressed = unsafe { std::slice::from_raw_parts(out10.as_ptr() as *const u8, s10) };
        let mut decomp = Decompressor::new();
        let mut recovered = vec![MaybeUninit::uninit(); text.len()];
        let (dres, _, dsize) = unsafe { decomp.decompress_uninit(compressed, &mut recovered) };
        assert_eq!(dres, DecompressResult::Success);
        let recovered =
            unsafe { std::slice::from_raw_parts(recovered.as_ptr() as *const u8, dsize) };
        assert_eq!(recovered, &text[..]);

        // Mixed repeating + random bytes introduce literal symbols unseen in pass 1.
        let mut mixed = Vec::with_capacity(64 * 1024);
        let mut seed = 0x1234_5678u32;
        for i in 0..(64 * 1024) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % 64 < 48 {
                mixed.push(b"the quick brown fox jumps over the lazy dog 0123"[i % 48]);
            } else {
                mixed.push((seed >> 24) as u8);
            }
        }
        let (r6m, s6m, _) = c6.compress(&mixed, &mut out6, FlushMode::Finish);
        let (r10m, s10m, _) = c10.compress(&mixed, &mut out10, FlushMode::Finish);
        assert_eq!(r6m, CompressResult::Success);
        assert_eq!(r10m, CompressResult::Success);
        assert!(
            s10m <= s6m + s6m / 100,
            "expected level 10 ({s10m} bytes) close to or smaller than level 6 ({s6m} bytes)"
        );

        let compressed_m = unsafe { std::slice::from_raw_parts(out10.as_ptr() as *const u8, s10m) };
        let mut recovered_m = vec![MaybeUninit::uninit(); mixed.len()];
        let (dres_m, _, dsize_m) =
            unsafe { decomp.decompress_uninit(compressed_m, &mut recovered_m) };
        assert_eq!(dres_m, DecompressResult::Success);
        let recovered_m =
            unsafe { std::slice::from_raw_parts(recovered_m.as_ptr() as *const u8, dsize_m) };
        assert_eq!(recovered_m, &mixed[..]);
    }
}
