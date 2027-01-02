#![deny(unsafe_op_in_unsafe_fn)]
mod block;
#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "bmi2",
        target_feature = "ssse3",
        target_feature = "sse4.1"
    ))
))]
mod fast;
mod huffman;
mod tables;

use crate::common::*;
use std::cmp::min;

#[cfg(target_arch = "x86_64")]
mod x86;

pub use self::tables::{
    LITLEN_ENOUGH, LITLEN_TABLEBITS, OFFSET_ENOUGH, OFFSET_TABLEBITS, PRECODE_ENOUGH,
    PRECODE_TABLEBITS,
};

#[macro_export]
#[doc(hidden)]
macro_rules! refill_bits_internal {
    ($input:expr, $in_idx:expr, $bitbuf:expr, $bitsleft:expr) => {
        if $bitsleft < 32 {
            if $input.len().saturating_sub($in_idx) >= 8 {
                let word = unsafe { ($input.as_ptr().add($in_idx) as *const u64).read_unaligned() };
                let word = u64::from_le(word);
                $bitbuf |= word << $bitsleft;
                let consumed = (63 - $bitsleft) >> 3;
                $in_idx += consumed as usize;
                $bitsleft |= 56;
            } else {
                while $bitsleft < 32 && $in_idx < $input.len() {
                    $bitbuf |= ($input[$in_idx] as u64) << $bitsleft;
                    $in_idx += 1;
                    $bitsleft += 8;
                }
            }
        }
    };
}

pub(crate) use refill_bits_internal as refill_bits;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompressorState {
    Start,
    BlockHeader,
    DynamicHeader,
    BlockBody,
    BlockBodyOffset { length: usize, extra_bits: u32 },
    UncompressedHeader,
    UncompressedBody { len: usize },
    Done,
    Failed,
}

#[derive(Clone)]
pub struct Decompressor {
    pub precode_decode_table: [u32; PRECODE_ENOUGH],
    pub litlen_decode_table: [u32; LITLEN_ENOUGH],
    pub offset_decode_table: [u32; OFFSET_ENOUGH],

    pub precode_lens: [u8; DEFLATE_NUM_PRECODE_SYMS],
    pub lens: [u8; DEFLATE_NUM_LITLEN_SYMS + DEFLATE_NUM_OFFSET_SYMS + DEFLATE_MAX_LENS_OVERRUN],
    pub sorted_syms: [u16; DEFLATE_MAX_NUM_SYMS],

    pub litlen_tablebits: usize,
    pub static_codes_loaded: bool,

    pub bitbuf: u64,
    pub bitsleft: u32,
    pub state: DecompressorState,
    pub is_final_block: bool,
}

#[derive(Debug, PartialEq, Eq)]
#[must_use = "Decompression result must be checked for errors"]
pub enum DecompressResult {
    Success,
    BadData,
    ShortOutput,
    InsufficientSpace,
    ShortInput,
}

crate::impl_default_new!(Decompressor);

impl Decompressor {
    pub fn new() -> Self {
        Self {
            precode_decode_table: [0; PRECODE_ENOUGH],
            litlen_decode_table: [0; LITLEN_ENOUGH],
            offset_decode_table: [0; OFFSET_ENOUGH],
            precode_lens: [0; DEFLATE_NUM_PRECODE_SYMS],
            lens: [0; DEFLATE_NUM_LITLEN_SYMS + DEFLATE_NUM_OFFSET_SYMS + DEFLATE_MAX_LENS_OVERRUN],
            sorted_syms: [0; DEFLATE_MAX_NUM_SYMS],
            litlen_tablebits: LITLEN_TABLEBITS,
            static_codes_loaded: false,
            bitbuf: 0,
            bitsleft: 0,
            state: DecompressorState::Start,
            is_final_block: false,
        }
    }

    /// Decompresses a raw DEFLATE stream into an uninitialized output buffer.
    ///
    /// # Safety
    ///
    /// On `DecompressResult::Success`, only the first `out_produced` bytes of `output`
    /// are guaranteed to be initialized.
    pub unsafe fn decompress_uninit(
        &mut self,
        input: &[u8],
        output: &mut [std::mem::MaybeUninit<u8>],
    ) -> (DecompressResult, usize, usize) {
        let out_ptr = output.as_mut_ptr() as *mut u8;
        let out_len = output.len();
        self.decompress_ptr(input, out_ptr, out_len)
    }

    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> (DecompressResult, usize, usize) {
        self.decompress_ptr(input, output.as_mut_ptr(), output.len())
    }

    /// Resets the streaming state so the decompressor can decode a new stream.
    pub fn reset(&mut self) {
        self.reset_stream_state();
    }

    fn reset_stream_state(&mut self) {
        self.state = DecompressorState::Start;
        self.is_final_block = false;
        self.bitbuf = 0;
        self.bitsleft = 0;
    }

    fn decompress_ptr(
        &mut self,
        input: &[u8],
        out_ptr: *mut u8,
        out_len: usize,
    ) -> (DecompressResult, usize, usize) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "bmi2",
            target_feature = "ssse3",
            target_feature = "sse4.1"
        ))]
        {
            let res = unsafe { x86::decompress_bmi2_avx2_ptr(self, input, out_ptr, out_len) };
            self.reset_stream_state();
            res
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(target_feature = "avx2"),
            target_feature = "bmi2",
            target_feature = "ssse3",
            target_feature = "sse4.1"
        ))]
        {
            let res = if is_x86_feature_detected!("avx2") {
                unsafe { x86::decompress_bmi2_avx2_ptr(self, input, out_ptr, out_len) }
            } else {
                unsafe { x86::decompress_bmi2_ptr(self, input, out_ptr, out_len) }
            };
            self.reset_stream_state();
            res
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "bmi2",
            target_feature = "ssse3",
            target_feature = "sse4.1"
        )))]
        {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("ssse3")
                    && is_x86_feature_detected!("sse4.1")
                {
                    let res = unsafe { x86::decompress_bmi2_avx2_ptr(self, input, out_ptr, out_len) };
                    self.reset_stream_state();
                    return res;
                }
                if is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("ssse3")
                    && is_x86_feature_detected!("sse4.1")
                {
                    let res = unsafe { x86::decompress_bmi2_ptr(self, input, out_ptr, out_len) };
                    self.reset_stream_state();
                    return res;
                }
            }

            let res = unsafe { fast::decompress_fast_ptr(self, input, out_ptr, out_len) };
            self.reset_stream_state();
            res
        }
    }

    pub fn decompress_streaming(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        out_idx: &mut usize,
    ) -> (DecompressResult, usize, usize) {
        if self.state == DecompressorState::Failed {
            return (DecompressResult::BadData, 0, 0);
        }
        if *out_idx > output.len() {
            return (DecompressResult::InsufficientSpace, 0, 0);
        }
        unsafe { self.decompress_streaming_ptr(input, output.as_mut_ptr(), output.len(), out_idx) }
    }

    #[inline(always)]
    fn mask_bitbuf(&mut self) {
        if self.bitsleft == 0 {
            self.bitbuf = 0;
        } else if self.bitsleft < 64 {
            self.bitbuf &= (1u64 << self.bitsleft) - 1;
        }
    }

    #[inline(always)]
    fn return_unused_bytes(&mut self, in_idx: &mut usize) {
        let give_back = ((self.bitsleft / 8) as usize).min(*in_idx);
        *in_idx -= give_back;
        self.bitsleft -= (give_back * 8) as u32;
        self.mask_bitbuf();
    }

    unsafe fn decompress_streaming_ptr(
        &mut self,
        input: &[u8],
        out_ptr: *mut u8,
        out_len: usize,
        out_idx: &mut usize,
    ) -> (DecompressResult, usize, usize) {
        if self.state == DecompressorState::Failed {
            return (DecompressResult::BadData, 0, 0);
        }
        let res = unsafe { self.decompress_streaming_ptr_inner(input, out_ptr, out_len, out_idx) };
        if res.0 == DecompressResult::BadData {
            self.state = DecompressorState::Failed;
            self.bitbuf = 0;
            self.bitsleft = 0;
            return res;
        }
        // Clear any uncounted bits loaded past `in_idx` by word refills before returning to the caller.
        self.mask_bitbuf();
        res
    }

    unsafe fn decompress_streaming_ptr_inner(
        &mut self,
        input: &[u8],
        out_ptr: *mut u8,
        out_len: usize,
        out_idx: &mut usize,
    ) -> (DecompressResult, usize, usize) {
        let mut in_idx = 0;
        let start_out_idx = *out_idx;

        loop {
            match self.state {
                DecompressorState::Start => {
                    refill_bits!(input, in_idx, self.bitbuf, self.bitsleft);
                    if self.bitsleft < 3 {
                        return (
                            DecompressResult::ShortInput,
                            in_idx,
                            *out_idx - start_out_idx,
                        );
                    }
                    self.is_final_block = (self.bitbuf & 1) != 0;
                    let block_type = ((self.bitbuf >> 1) & 3) as u8;
                    self.bitbuf >>= 3;
                    self.bitsleft -= 3;

                    match block_type {
                        DEFLATE_BLOCKTYPE_UNCOMPRESSED => {
                            self.state = DecompressorState::UncompressedHeader
                        }
                        DEFLATE_BLOCKTYPE_STATIC_HUFFMAN => {
                            self.load_static_huffman_codes();
                            self.state = DecompressorState::BlockBody;
                        }
                        DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN => {
                            self.state = DecompressorState::DynamicHeader
                        }
                        _ => return (DecompressResult::BadData, in_idx, *out_idx - start_out_idx),
                    }
                }
                DecompressorState::DynamicHeader => {
                    let checkpoint = (in_idx, self.bitbuf, self.bitsleft);
                    let res = self.read_dynamic_huffman_header(input, &mut in_idx);
                    if res == DecompressResult::ShortInput {
                        (in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                    }
                    if res == DecompressResult::Success {
                        self.state = DecompressorState::BlockBody;
                    } else {
                        return (res, in_idx, *out_idx - start_out_idx);
                    }
                }
                DecompressorState::BlockBody | DecompressorState::BlockBodyOffset { .. } => {
                    let res = unsafe {
                        self.decompress_huffman_block_ptr(
                            input,
                            &mut in_idx,
                            out_ptr,
                            out_len,
                            out_idx,
                        )
                    };
                    if res == DecompressResult::Success {
                        if self.is_final_block {
                            self.state = DecompressorState::Done;
                            self.return_unused_bytes(&mut in_idx);
                            return (DecompressResult::Success, in_idx, *out_idx - start_out_idx);
                        }
                        self.state = DecompressorState::Start;
                    } else {
                        if res == DecompressResult::InsufficientSpace {
                            self.return_unused_bytes(&mut in_idx);
                        }
                        return (res, in_idx, *out_idx - start_out_idx);
                    }
                }
                DecompressorState::UncompressedHeader => {
                    let skip = self.bitsleft & 7;
                    self.bitbuf >>= skip;
                    self.bitsleft -= skip;
                    self.mask_bitbuf();
                    // Buffered bytes may come from an earlier streaming call.
                    while self.bitsleft < 32 && in_idx < input.len() {
                        self.bitbuf |= (input[in_idx] as u64) << self.bitsleft;
                        self.bitsleft += 8;
                        in_idx += 1;
                    }
                    if self.bitsleft < 32 {
                        return (
                            DecompressResult::ShortInput,
                            in_idx,
                            *out_idx - start_out_idx,
                        );
                    }
                    let len = (self.bitbuf & 0xffff) as usize;
                    let nlen = ((self.bitbuf >> 16) & 0xffff) as usize;
                    self.bitbuf >>= 32;
                    self.bitsleft -= 32;
                    if len != (!nlen & 0xFFFF) {
                        return (DecompressResult::BadData, in_idx, *out_idx - start_out_idx);
                    }
                    self.state = DecompressorState::UncompressedBody { len };
                }
                DecompressorState::UncompressedBody { len } => {
                    let mut remaining = len;
                    while remaining > 0 && self.bitsleft >= 8 && *out_idx < out_len {
                        unsafe { *out_ptr.add(*out_idx) = self.bitbuf as u8 };
                        self.bitbuf >>= 8;
                        self.bitsleft -= 8;
                        *out_idx += 1;
                        remaining -= 1;
                    }
                    // The word refill may leave uncounted bits above the valid bytes.
                    self.mask_bitbuf();
                    let available_in = input.len() - in_idx;
                    let available_out = out_len - *out_idx;
                    let copy_len = min(remaining, min(available_in, available_out));

                    if copy_len > 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                input.as_ptr().add(in_idx),
                                out_ptr.add(*out_idx),
                                copy_len,
                            );
                        }
                        in_idx += copy_len;
                        *out_idx += copy_len;
                    }
                    let new_len = remaining - copy_len;

                    if new_len == 0 {
                        if self.is_final_block {
                            self.state = DecompressorState::Done;
                            self.return_unused_bytes(&mut in_idx);
                            return (DecompressResult::Success, in_idx, *out_idx - start_out_idx);
                        }
                        self.state = DecompressorState::Start;
                    } else {
                        self.state = DecompressorState::UncompressedBody { len: new_len };
                        if *out_idx == out_len {
                            self.return_unused_bytes(&mut in_idx);
                            return (
                                DecompressResult::InsufficientSpace,
                                in_idx,
                                *out_idx - start_out_idx,
                            );
                        }
                        if in_idx == input.len() {
                            return (
                                DecompressResult::ShortInput,
                                in_idx,
                                *out_idx - start_out_idx,
                            );
                        }
                    }
                }
                DecompressorState::Done => {
                    return (DecompressResult::Success, in_idx, *out_idx - start_out_idx);
                }
                _ => return (DecompressResult::BadData, in_idx, *out_idx - start_out_idx),
            }
        }
    }

    /// Decompresses a zlib-wrapped DEFLATE stream into an uninitialized output buffer.
    ///
    /// # Safety
    ///
    /// On `DecompressResult::Success`, only the first `out_produced` bytes of `output`
    /// are guaranteed to be initialized.
    pub unsafe fn decompress_zlib_uninit(
        &mut self,
        input: &[u8],
        output: &mut [std::mem::MaybeUninit<u8>],
    ) -> (DecompressResult, usize, usize) {
        self.reset_stream_state();
        if input.len() < ZLIB_MIN_HEADER_SIZE {
            return (DecompressResult::ShortInput, 0, 0);
        }

        let hdr = u16::from_be_bytes([input[0], input[1]]);
        if !hdr.is_multiple_of(31)
            || ((hdr >> 8) & 0xF) as u8 != ZLIB_CM_DEFLATE
            || ((hdr >> 12) & 0xF) as u8 > ZLIB_CINFO_32K_WINDOW
            || (hdr >> 5) & 1 != 0
        {
            return (DecompressResult::BadData, 0, 0);
        }

        if input.len() < ZLIB_MIN_OVERHEAD {
            return (DecompressResult::ShortInput, 0, 0);
        }

        let (res, in_consumed, out_produced) =
            unsafe { self.decompress_uninit(&input[ZLIB_MIN_HEADER_SIZE..], output) };

        if res != DecompressResult::Success {
            return (res, in_consumed + ZLIB_MIN_HEADER_SIZE, out_produced);
        }

        let footer = ZLIB_MIN_HEADER_SIZE + in_consumed;
        if input.len() - footer < ZLIB_FOOTER_SIZE {
            return (DecompressResult::ShortInput, footer, out_produced);
        }

        let out_slice =
            unsafe { std::slice::from_raw_parts(output.as_ptr() as *const u8, out_produced) };
        let actual_adler = crate::adler32::adler32(1, out_slice);
        let expected_adler = u32::from_be_bytes([
            input[footer],
            input[footer + 1],
            input[footer + 2],
            input[footer + 3],
        ]);

        let total_consumed = footer + ZLIB_FOOTER_SIZE;
        if actual_adler != expected_adler {
            return (DecompressResult::BadData, total_consumed, out_produced);
        }

        (DecompressResult::Success, total_consumed, out_produced)
    }

    pub fn decompress_zlib(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> (DecompressResult, usize, usize) {
        let output_uninit = slice_as_uninit_mut(output);
        unsafe { self.decompress_zlib_uninit(input, output_uninit) }
    }

    /// Decompresses a gzip-wrapped DEFLATE stream into an uninitialized output buffer.
    ///
    /// # Safety
    ///
    /// On `DecompressResult::Success`, only the first `out_produced` bytes of `output`
    /// are guaranteed to be initialized.
    pub unsafe fn decompress_gzip_uninit(
        &mut self,
        input: &[u8],
        output: &mut [std::mem::MaybeUninit<u8>],
    ) -> (DecompressResult, usize, usize) {
        self.reset_stream_state();
        if input.len() < GZIP_MIN_HEADER_SIZE {
            return (DecompressResult::ShortInput, 0, 0);
        }

        if input[0] != GZIP_ID1 || input[1] != GZIP_ID2 || input[2] != GZIP_CM_DEFLATE {
            return (DecompressResult::BadData, 0, 0);
        }

        let flg = input[3];
        if flg & GZIP_FRESERVED != 0 {
            return (DecompressResult::BadData, 0, 0);
        }

        let mut in_idx = GZIP_MIN_HEADER_SIZE;

        if flg & GZIP_FEXTRA != 0 {
            if input.len() - in_idx < 2 {
                return (DecompressResult::ShortInput, 0, 0);
            }
            let xlen = u16::from_le_bytes([input[in_idx], input[in_idx + 1]]) as usize;
            in_idx = match in_idx.checked_add(2 + xlen) {
                Some(next) if next <= input.len() => next,
                _ => return (DecompressResult::ShortInput, 0, 0),
            };
        }

        if flg & GZIP_FNAME != 0 {
            let Some(nul) = input[in_idx..].iter().position(|&b| b == 0) else {
                return (DecompressResult::ShortInput, 0, 0);
            };
            in_idx += nul + 1;
        }

        if flg & GZIP_FCOMMENT != 0 {
            let Some(nul) = input[in_idx..].iter().position(|&b| b == 0) else {
                return (DecompressResult::ShortInput, 0, 0);
            };
            in_idx += nul + 1;
        }

        if flg & GZIP_FHCRC != 0 {
            if input.len() - in_idx < 2 {
                return (DecompressResult::ShortInput, 0, 0);
            }
            let expected_crc = u16::from_le_bytes([input[in_idx], input[in_idx + 1]]);
            if crate::crc32::crc32(0, &input[..in_idx]) as u16 != expected_crc {
                return (DecompressResult::BadData, 0, 0);
            }
            in_idx += 2;
        }

        if input.len() - in_idx < GZIP_FOOTER_SIZE {
            return (DecompressResult::ShortInput, 0, 0);
        }

        let (res, in_consumed, out_produced) =
            unsafe { self.decompress_uninit(&input[in_idx..], output) };

        if res != DecompressResult::Success {
            return (res, in_idx + in_consumed, out_produced);
        }

        let footer = in_idx + in_consumed;
        if input.len() - footer < GZIP_FOOTER_SIZE {
            return (DecompressResult::ShortInput, footer, out_produced);
        }

        let out_slice =
            unsafe { std::slice::from_raw_parts(output.as_ptr() as *const u8, out_produced) };
        let actual_crc = crate::crc32::crc32(0, out_slice);
        let expected_crc = u32::from_le_bytes([
            input[footer],
            input[footer + 1],
            input[footer + 2],
            input[footer + 3],
        ]);
        let total_consumed = footer + GZIP_FOOTER_SIZE;

        if actual_crc != expected_crc {
            return (DecompressResult::BadData, total_consumed, out_produced);
        }

        let expected_isize = u32::from_le_bytes([
            input[footer + 4],
            input[footer + 5],
            input[footer + 6],
            input[footer + 7],
        ]);

        if (out_produced as u32) != expected_isize {
            return (DecompressResult::BadData, total_consumed, out_produced);
        }

        (DecompressResult::Success, total_consumed, out_produced)
    }

    pub fn decompress_gzip(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> (DecompressResult, usize, usize) {
        let output_uninit = slice_as_uninit_mut(output);
        unsafe { self.decompress_gzip_uninit(input, output_uninit) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_body_offset_extra_bits_and_rollback() {
        let bits: u64 = 0b01100 | (0b10 << 5);
        let input = (bits as u16).to_le_bytes();

        let mut d = Decompressor::new();
        d.load_static_huffman_codes();
        d.is_final_block = true;
        d.state = DecompressorState::BlockBodyOffset {
            length: 4,
            extra_bits: 0,
        };

        let mut out = b"ABCDEFGHIJKxxxx".to_vec();
        let mut out_idx = 11;
        let (res, consumed, _) = d.decompress_streaming(&input, &mut out[..14], &mut out_idx);
        assert_eq!(res, DecompressResult::InsufficientSpace);
        assert_eq!(out_idx, 11);
        assert!(matches!(
            d.state,
            DecompressorState::BlockBodyOffset { length: 4, .. }
        ));

        let (res, _, _) = d.decompress_streaming(&input[consumed..], &mut out, &mut out_idx);
        assert_eq!(res, DecompressResult::Success);
        assert_eq!(out_idx, 15);
        assert_eq!(&out[11..15], b"ABCD");

        let mut d2 = Decompressor::new();
        d2.load_static_huffman_codes();
        d2.is_final_block = true;
        d2.state = DecompressorState::BlockBodyOffset {
            length: 4,
            extra_bits: 0,
        };
        d2.bitbuf = 0b01100;
        d2.bitsleft = 5;
        let mut out2 = b"ABCDEFGHIJKxxxx".to_vec();
        let mut out_idx2 = 11;
        let (res_short, consumed2, _) = d2.decompress_streaming(&[], &mut out2, &mut out_idx2);
        assert_eq!(res_short, DecompressResult::ShortInput);
        assert_eq!(consumed2, 0);
        assert_eq!(d2.bitbuf, 0b01100);
        assert_eq!(d2.bitsleft, 5);

        let rest = [0b10u8, 0u8];
        let (res_done, _, _) = d2.decompress_streaming(&rest, &mut out2, &mut out_idx2);
        assert_eq!(res_done, DecompressResult::Success);
        assert_eq!(&out2[11..15], b"ABCD");
    }

    #[test]
    fn test_block_body_offset_subtable_rollback() {
        let mut d = Decompressor::new();
        let mut litlen_lens = [0u8; DEFLATE_NUM_LITLEN_SYMS];
        litlen_lens[DEFLATE_END_OF_BLOCK] = 1;
        d.lens[..257].copy_from_slice(&litlen_lens[..257]);
        assert!(d.build_litlen_decode_table(257));

        let mut off_lens = [0u8; DEFLATE_NUM_OFFSET_SYMS];
        off_lens[0] = 1;
        off_lens[1] = 2;
        off_lens[2] = 3;
        off_lens[3] = 4;
        off_lens[4] = 5;
        off_lens[5] = 6;
        off_lens[7] = 7;
        off_lens[8] = 8;
        off_lens[6] = 9;
        off_lens[9] = 9;
        d.lens[257..257 + 10].copy_from_slice(&off_lens[..10]);
        assert!(d.build_offset_decode_table(257, 10));

        let bits: u64 = 0x0FF | (0b10 << 9);
        let input = (bits as u16).to_le_bytes();

        d.is_final_block = true;
        d.state = DecompressorState::BlockBodyOffset {
            length: 4,
            extra_bits: 0,
        };
        let mut out = b"ABCDEFGHIJKxxxx".to_vec();
        let mut out_idx = 11;
        let (res_short, consumed, _) =
            d.decompress_streaming(&input[..1], &mut out, &mut out_idx);
        assert_eq!(res_short, DecompressResult::ShortInput);
        assert_eq!(consumed, 0);
        assert_eq!(d.bitsleft, 0);
        assert_eq!(d.bitbuf, 0);

        let (res_done, _, _) = d.decompress_streaming(&input[consumed..], &mut out, &mut out_idx);
        assert_eq!(res_done, DecompressResult::Success);
        assert_eq!(out_idx, 15);
        assert_eq!(&out[11..15], b"ABCD");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_all_decoder_backends_parity_fuzz() {
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("ssse3")
            && is_x86_feature_detected!("sse4.1"))
        {
            return;
        }
        use crate::compress::{CompressResult, Compressor, FlushMode};
        use std::mem::MaybeUninit;

        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // 1. Valid compressed streams across levels 0..=12 and boundary lengths + trailing garbage
        for level in [0usize, 1, 4, 6, 9, 10, 12] {
            let mut comp = Compressor::new(level);
            for &len in &[0usize, 1, 2, 3, 15, 16, 257, 258, 260, 261, 275, 276, 1024, 8192] {
                let mut data = vec![0u8; len];
                let mode = (next_u64() % 4) as usize;
                for (i, b) in data.iter_mut().enumerate() {
                    *b = match mode {
                        0 => (next_u64() & 0xFF) as u8,
                        1 => b'A' + (i % 7) as u8,
                        2 => if i % 19 == 0 { (next_u64() & 0xFF) as u8 } else { 0x42 },
                        _ => ((i / 13) % 23) as u8,
                    };
                }
                let bound = Compressor::deflate_compress_bound(len);
                let mut cbuf = vec![MaybeUninit::uninit(); bound];
                let (cres, csz, _) = comp.compress(&data, &mut cbuf, FlushMode::Finish);
                assert_eq!(cres, CompressResult::Success);
                let mut stream =
                    unsafe { std::slice::from_raw_parts(cbuf.as_ptr() as *const u8, csz).to_vec() };
                let exact = stream.len();
                stream.extend_from_slice(&[0xA5; 32]);

                for &out_cap in &[len, len.saturating_sub(1), len + 300] {
                    let mut o_avx2 = vec![0xCCu8; out_cap];
                    let mut o_fast = vec![0xCCu8; out_cap];
                    let mut o_str = vec![0xCCu8; out_cap];
                    let r_avx2 = unsafe {
                        x86::decompress_bmi2_avx2_ptr(
                            &mut Decompressor::new(),
                            &stream,
                            o_avx2.as_mut_ptr(),
                            out_cap,
                        )
                    };
                    let r_fast = unsafe {
                        fast::decompress_fast_ptr(
                            &mut Decompressor::new(),
                            &stream,
                            o_fast.as_mut_ptr(),
                            out_cap,
                        )
                    };
                    let mut out_idx = 0;
                    let r_str = Decompressor::new().decompress_streaming(&stream, &mut o_str, &mut out_idx);

                    assert_eq!(r_avx2.0, r_fast.0, "avx2 vs fast res level={level} len={len} cap={out_cap}");
                    assert_eq!(r_avx2.0, r_str.0, "avx2 vs stream res level={level} len={len} cap={out_cap}");
                    if out_cap >= len {
                        assert_eq!(r_avx2, (DecompressResult::Success, exact, len));
                        assert_eq!(r_fast, (DecompressResult::Success, exact, len));
                        assert_eq!(r_str, (DecompressResult::Success, exact, len));
                        assert_eq!(&o_avx2[..len], &data[..]);
                        assert_eq!(&o_fast[..len], &data[..]);
                        assert_eq!(&o_str[..len], &data[..]);
                    }
                    #[cfg(not(all(
                        target_feature = "avx2",
                        target_feature = "bmi2",
                        target_feature = "ssse3",
                        target_feature = "sse4.1"
                    )))]
                    {
                        let mut o_bmi2 = vec![0xCCu8; out_cap];
                        let r_bmi2 = unsafe {
                            x86::decompress_bmi2_ptr(
                                &mut Decompressor::new(),
                                &stream,
                                o_bmi2.as_mut_ptr(),
                                out_cap,
                            )
                        };
                        assert_eq!(r_avx2.0, r_bmi2.0);
                        if out_cap >= len {
                            assert_eq!(r_bmi2, (DecompressResult::Success, exact, len));
                            assert_eq!(&o_bmi2[..len], &data[..]);
                        }
                    }
                }
            }
        }

        // 2. Random / mutated bitstreams across one-shot backends
        let base_comp = {
            let mut comp = Compressor::new(6);
            let sample = b"the quick brown fox jumps over the lazy dog! ".repeat(40);
            let bound = Compressor::deflate_compress_bound(sample.len());
            let mut cbuf = vec![MaybeUninit::uninit(); bound];
            let (cres, csz, _) = comp.compress(&sample, &mut cbuf, FlushMode::Finish);
            assert_eq!(cres, CompressResult::Success);
            unsafe { std::slice::from_raw_parts(cbuf.as_ptr() as *const u8, csz).to_vec() }
        };

        for iter in 0..10_000usize {
            let mut inp = if iter % 2 == 0 {
                let mut v = base_comp.clone();
                let flips = 1 + (next_u64() % 4) as usize;
                for _ in 0..flips {
                    let idx = (next_u64() as usize) % v.len();
                    v[idx] ^= 1u8 << ((next_u64() & 7) as u32);
                }
                if next_u64() % 3 == 0 {
                    let new_len = (next_u64() as usize) % (v.len() + 1);
                    v.truncate(new_len);
                }
                v
            } else {
                let n = (next_u64() % 96) as usize;
                (0..n).map(|_| (next_u64() & 0xFF) as u8).collect()
            };
            if iter % 5 == 0 {
                inp.extend_from_slice(&[0x55; 32]);
            }
            let out_cap = match iter % 6 {
                0 => 0,
                1 => 260,
                2 => 261,
                3 => 275,
                4 => 276,
                _ => 2048,
            };
            let mut o_avx2 = vec![0xAAu8; out_cap];
            let mut o_fast = vec![0xAAu8; out_cap];

            let r_avx2 = unsafe {
                x86::decompress_bmi2_avx2_ptr(
                    &mut Decompressor::new(),
                    &inp,
                    o_avx2.as_mut_ptr(),
                    out_cap,
                )
            };
            let r_fast = unsafe {
                fast::decompress_fast_ptr(
                    &mut Decompressor::new(),
                    &inp,
                    o_fast.as_mut_ptr(),
                    out_cap,
                )
            };
            assert_eq!(r_avx2.0, r_fast.0, "iter={iter} avx2={r_avx2:?} fast={r_fast:?}");
            if r_avx2.0 == DecompressResult::Success {
                assert_eq!(r_avx2, r_fast, "iter={iter}");
                assert_eq!(&o_avx2[..r_avx2.2], &o_fast[..r_fast.2], "iter={iter}");
            }
            #[cfg(not(all(
                target_feature = "avx2",
                target_feature = "bmi2",
                target_feature = "ssse3",
                target_feature = "sse4.1"
            )))]
            {
                let mut o_bmi2 = vec![0xAAu8; out_cap];
                let r_bmi2 = unsafe {
                    x86::decompress_bmi2_ptr(
                        &mut Decompressor::new(),
                        &inp,
                        o_bmi2.as_mut_ptr(),
                        out_cap,
                    )
                };
                assert_eq!(r_avx2.0, r_bmi2.0, "iter={iter} avx2={r_avx2:?} bmi2={r_bmi2:?}");
                if r_avx2.0 == DecompressResult::Success {
                    assert_eq!(r_avx2, r_bmi2, "iter={iter}");
                    assert_eq!(&o_avx2[..r_avx2.2], &o_bmi2[..r_bmi2.2], "iter={iter}");
                }
            }
        }
    }
}
