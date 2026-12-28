#[cfg(target_arch = "x86_64")]
mod offsets_small;
#[cfg(target_arch = "x86_64")]
mod offsets_wide;

#[cfg(target_arch = "x86_64")]
use self::offsets_small::{
    decompress_fill_pattern, decompress_offset_3, decompress_offset_5, decompress_offset_6,
    decompress_offset_7, decompress_offset_9, decompress_offset_10, decompress_offset_11,
    decompress_offset_12, decompress_offset_13, decompress_offset_14, decompress_offset_15,
};
#[cfg(target_arch = "x86_64")]
use self::offsets_wide::copy_match_offset_ge_16;
use crate::decompress::tables::{
    HUFFDEC_END_OF_BLOCK, HUFFDEC_EXCEPTIONAL, HUFFDEC_SUBTABLE_POINTER, OFFSET_TABLEBITS,
};
use crate::decompress::{
    DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN, DEFLATE_BLOCKTYPE_STATIC_HUFFMAN,
    DEFLATE_BLOCKTYPE_UNCOMPRESSED, DecompressResult, Decompressor, refill_bits,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
macro_rules! copy_match_bmi2_body {
    ($out_next:expr, $src:expr, $offset:expr, $length:expr, $use_avx2:expr) => {{
        let out_next = $out_next;
        let src = $src;
        let offset = $offset;
        let length = $length;
        if offset >= 16 {
            if offset >= length {
                if $use_avx2 && length >= 32 {
                    let mut i = 0;
                    while i + 32 < length {
                        let chunk = _mm256_loadu_si256(src.add(i) as *const __m256i);
                        _mm256_storeu_si256(out_next.add(i) as *mut __m256i, chunk);
                        i += 32;
                    }
                    let tail = _mm256_loadu_si256(src.add(length - 32) as *const __m256i);
                    _mm256_storeu_si256(out_next.add(length - 32) as *mut __m256i, tail);
                    return;
                }
                let v = _mm_loadu_si128(src as *const __m128i);
                _mm_storeu_si128(out_next as *mut __m128i, v);
                if length > 16 {
                    let mut i = 16;
                    while i + 16 < length {
                        let chunk = _mm_loadu_si128(src.add(i) as *const __m128i);
                        _mm_storeu_si128(out_next.add(i) as *mut __m128i, chunk);
                        i += 16;
                    }
                    let tail = _mm_loadu_si128(src.add(length - 16) as *const __m128i);
                    _mm_storeu_si128(out_next.add(length - 16) as *mut __m128i, tail);
                }
            } else if offset > 64 {
                // offset > 64 and length > offset (>= 66), so 32-byte/16-byte chunks always read
                // strictly written bytes without entering the 16..=64 overlapping match table.
                if $use_avx2 {
                    let mut i = 0;
                    while i + 32 < length {
                        let chunk = _mm256_loadu_si256(src.add(i) as *const __m256i);
                        _mm256_storeu_si256(out_next.add(i) as *mut __m256i, chunk);
                        i += 32;
                    }
                    let tail = _mm256_loadu_si256(src.add(length - 32) as *const __m256i);
                    _mm256_storeu_si256(out_next.add(length - 32) as *mut __m256i, tail);
                } else {
                    let mut i = 0;
                    while i + 16 < length {
                        let chunk = _mm_loadu_si128(src.add(i) as *const __m128i);
                        _mm_storeu_si128(out_next.add(i) as *mut __m128i, chunk);
                        i += 16;
                    }
                    let tail = _mm_loadu_si128(src.add(length - 16) as *const __m128i);
                    _mm_storeu_si128(out_next.add(length - 16) as *mut __m128i, tail);
                }
            } else {
                let v = _mm_loadu_si128(src as *const __m128i);
                _mm_storeu_si128(out_next as *mut __m128i, v);
                copy_match_offset_ge_16(out_next, src, v, offset, length);
            }
        } else if offset >= length {
            if length >= 8 {
                let a = (src as *const u64).read_unaligned();
                let b = (src.add(length - 8) as *const u64).read_unaligned();
                (out_next as *mut u64).write_unaligned(a);
                (out_next.add(length - 8) as *mut u64).write_unaligned(b);
            } else if length >= 4 {
                let a = (src as *const u32).read_unaligned();
                let b = (src.add(length - 4) as *const u32).read_unaligned();
                (out_next as *mut u32).write_unaligned(a);
                (out_next.add(length - 4) as *mut u32).write_unaligned(b);
            } else {
                std::ptr::copy_nonoverlapping(src, out_next, length);
            }
        } else {
            match offset {
                1 => {
                    let v_pattern = _mm_set1_epi8(*src as i8);
                    decompress_fill_pattern(out_next, v_pattern, length);
                }
                2 => {
                    let v_pattern =
                        _mm_set1_epi16(std::ptr::read_unaligned(src as *const u16) as i16);
                    decompress_fill_pattern(out_next, v_pattern, length);
                }
                4 => {
                    let v_pattern =
                        _mm_set1_epi32(std::ptr::read_unaligned(src as *const u32) as i32);
                    decompress_fill_pattern(out_next, v_pattern, length);
                }
                3 => decompress_offset_3(out_next, src, length),
                5 => decompress_offset_5(out_next, src, length),
                6 => decompress_offset_6(out_next, src, length),
                7 => decompress_offset_7(out_next, src, length),
                8 => {
                    let val = std::ptr::read_unaligned(src as *const u64);
                    let v_pattern = _mm_set1_epi64x(val as i64);
                    decompress_fill_pattern(out_next, v_pattern, length);
                }
                9 => decompress_offset_9(out_next, src, length),
                10 => decompress_offset_10(out_next, src, length),
                11 => decompress_offset_11(out_next, src, length),
                12 => decompress_offset_12(out_next, src, length),
                13 => decompress_offset_13(out_next, src, length),
                14 => decompress_offset_14(out_next, src, length),
                15 => decompress_offset_15(out_next, src, length),
                _ => unreachable!(),
            }
        }
    }};
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn copy_match_bmi2(out_next: *mut u8, src: *const u8, offset: usize, length: usize) {
    unsafe { copy_match_bmi2_body!(out_next, src, offset, length, false) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,ssse3,sse4.1")]
unsafe fn copy_match_bmi2_avx2(out_next: *mut u8, src: *const u8, offset: usize, length: usize) {
    unsafe { copy_match_bmi2_body!(out_next, src, offset, length, true) };
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_decompress_bmi2_fn {
    ($fn_name:ident, $copy_fn:ident, $($feat:tt)*) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature($($feat)*)]
        pub unsafe fn $fn_name(
            d: &mut Decompressor,
            input: &[u8],
            out_ptr: *mut u8,
            out_len: usize,
        ) -> (DecompressResult, usize, usize) {
            let mut out_idx = 0;
            let mut in_idx = 0;
            let in_len = input.len();
            let mut bitbuf = 0u64;
            let mut bitsleft = 0u32;
            let mut is_final_block = false;

            while !is_final_block {
                refill_bits!(input, in_idx, bitbuf, bitsleft);

                if bitsleft < 3 {
                    return (DecompressResult::BadData, 0, 0);
                }
                is_final_block = (bitbuf & 1) != 0;
                let block_type = ((bitbuf >> 1) & 3) as u8;
                bitbuf >>= 3;
                bitsleft -= 3;

                match block_type {
                    DEFLATE_BLOCKTYPE_UNCOMPRESSED => {
                        let unused_bytes = bitsleft / 8;
                        in_idx -= unused_bytes as usize;
                        bitbuf = 0;
                        bitsleft = 0;
                        if in_len - in_idx < 4 {
                            return (DecompressResult::BadData, 0, 0);
                        }
                        let len = u16::from_le_bytes([input[in_idx], input[in_idx + 1]]) as usize;
                        let nlen = u16::from_le_bytes([input[in_idx + 2], input[in_idx + 3]]) as usize;
                        in_idx += 4;
                        if len != (!nlen & 0xFFFF) {
                            return (DecompressResult::BadData, 0, 0);
                        }
                        if len > out_len - out_idx {
                            return (DecompressResult::InsufficientSpace, 0, 0);
                        }
                        if len > in_len - in_idx {
                            return (DecompressResult::BadData, 0, 0);
                        }
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                input.as_ptr().add(in_idx),
                                out_ptr.add(out_idx),
                                len,
                            );
                        }
                        in_idx += len;
                        out_idx += len;
                    }
                    DEFLATE_BLOCKTYPE_STATIC_HUFFMAN | DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN => {
                        if block_type == DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN {
                            d.bitbuf = bitbuf;
                            d.bitsleft = bitsleft;
                            let res = d.read_dynamic_huffman_header(input, &mut in_idx);
                            bitbuf = d.bitbuf;
                            bitsleft = d.bitsleft;
                            if res != DecompressResult::Success {
                                return (res, 0, 0);
                            }
                        } else {
                            d.load_static_huffman_codes();
                        }

                        let mut eob_found = false;
                        if in_len >= 15 && out_len >= 261 {
                            unsafe {
                                let in_ptr_start = input.as_ptr();
                                let in_fast_end = in_ptr_start.add(in_len - 15);
                                let mut in_next = in_ptr_start.add(in_idx);
                                let out_ptr_start = out_ptr;
                                let out_fast_end = out_ptr_start.add(out_len - 261);
                                let mut out_next = out_ptr_start.add(out_idx);

                                let litlen_tablebits = d.litlen_tablebits as u32;
                                let litlen_table = d.litlen_decode_table.as_ptr();
                                let offset_table = d.offset_decode_table.as_ptr();

                                // Reserve 258 output bytes for a max match plus 3 bytes for unrolled literals.
                                while in_next <= in_fast_end && out_next <= out_fast_end {
                                    debug_assert!(bitsleft < 64);
                                    let word = u64::from_le((in_next as *const u64).read_unaligned());
                                    bitbuf |= word << bitsleft;
                                    in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                                    bitsleft |= 56;

                                    let table_idx = _bzhi_u64(bitbuf, litlen_tablebits) as usize;
                                    let mut entry = *litlen_table.add(table_idx);

                                    if (entry as i32) < 0 {
                                        // After refill bitsleft >= 56 and litlen_tablebits <= 11, so up to
                                        // 4 main-table literals can be decoded without refilling (bitsleft >= 12).
                                        let total_bits = entry & 0xFF;
                                        bitbuf >>= total_bits;
                                        bitsleft -= total_bits;
                                        *out_next = (entry >> 16) as u8;
                                        out_next = out_next.add(1);

                                        entry = *litlen_table
                                            .add(_bzhi_u64(bitbuf, litlen_tablebits) as usize);
                                        if (entry as i32) < 0 {
                                            let tb2 = entry & 0xFF;
                                            bitbuf >>= tb2;
                                            bitsleft -= tb2;
                                            *out_next = (entry >> 16) as u8;
                                            out_next = out_next.add(1);

                                            entry = *litlen_table
                                                .add(_bzhi_u64(bitbuf, litlen_tablebits) as usize);
                                            if (entry as i32) < 0 {
                                                let tb3 = entry & 0xFF;
                                                bitbuf >>= tb3;
                                                bitsleft -= tb3;
                                                *out_next = (entry >> 16) as u8;
                                                out_next = out_next.add(1);

                                                entry = *litlen_table.add(_bzhi_u64(
                                                    bitbuf,
                                                    litlen_tablebits,
                                                )
                                                    as usize);
                                                if (entry as i32) < 0 {
                                                    let tb4 = entry & 0xFF;
                                                    bitbuf >>= tb4;
                                                    bitsleft -= tb4;
                                                    *out_next = (entry >> 16) as u8;
                                                    out_next = out_next.add(1);
                                                    continue;
                                                }
                                            }
                                        }
                                        // Fall through with the already-fetched non-literal entry.
                                        // At least 8 input bytes remain after the top-of-loop refill.
                                        let word =
                                            u64::from_le((in_next as *const u64).read_unaligned());
                                        bitbuf |= word << bitsleft;
                                        in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                                        bitsleft |= 56;
                                    }

                                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                        if entry & HUFFDEC_END_OF_BLOCK != 0 {
                                            bitbuf >>= entry as u8;
                                            bitsleft -= entry & 0xFF;
                                            eob_found = true;
                                            break;
                                        }
                                        if entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                                            let main_bits = entry & 0xFF;
                                            bitbuf >>= main_bits;
                                            bitsleft -= main_bits;
                                            let subtable_idx = (entry >> 16) as usize;
                                            let subtable_bits = (entry >> 8) & 0x3F;
                                            let sub_idx = _bzhi_u64(bitbuf, subtable_bits) as usize;
                                            entry = *litlen_table.add(subtable_idx + sub_idx);
                                            if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                                if entry & HUFFDEC_END_OF_BLOCK != 0 {
                                                    bitbuf >>= entry as u8;
                                                    bitsleft -= entry & 0xFF;
                                                    eob_found = true;
                                                    break;
                                                }
                                                in_idx = in_next.offset_from(in_ptr_start) as usize;
                                                out_idx =
                                                    out_next.offset_from(out_ptr_start) as usize;
                                                return (DecompressResult::BadData, in_idx, out_idx);
                                            }
                                        } else {
                                            in_idx = in_next.offset_from(in_ptr_start) as usize;
                                            out_idx = out_next.offset_from(out_ptr_start) as usize;
                                            return (DecompressResult::BadData, in_idx, out_idx);
                                        }
                                    }

                                    let saved_bitbuf = bitbuf;
                                    let total_bits = entry & 0xFF;
                                    bitbuf >>= total_bits;
                                    bitsleft -= total_bits;

                                    if (entry as i32) < 0 {
                                        *out_next = (entry >> 16) as u8;
                                        out_next = out_next.add(1);
                                    } else {
                                        let mut length = (entry >> 16) as usize;
                                        let len = (entry >> 8) & 0xFF;
                                        let extra_bits = total_bits - len;
                                        length += _bzhi_u64(saved_bitbuf >> len, extra_bits) as usize;

                                        // Max litlen+extra is 20 bits, leaving >= 36 bits for offset+extra (max 28).
                                        debug_assert!(bitsleft >= 28);

                                        let offset_idx =
                                            _bzhi_u64(bitbuf, OFFSET_TABLEBITS as u32) as usize;
                                        let mut entry = *offset_table.add(offset_idx);

                                        if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                            if entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                                                let main_bits = entry & 0xFF;
                                                bitbuf >>= main_bits;
                                                bitsleft -= main_bits;
                                                let subtable_idx = (entry >> 16) as usize;
                                                let subtable_bits = (entry >> 8) & 0x3F;
                                                let sub_idx =
                                                    _bzhi_u64(bitbuf, subtable_bits) as usize;
                                                entry = *offset_table.add(subtable_idx + sub_idx);
                                                if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                                    in_idx =
                                                        in_next.offset_from(in_ptr_start) as usize;
                                                    out_idx =
                                                        out_next.offset_from(out_ptr_start) as usize;
                                                    return (
                                                        DecompressResult::BadData,
                                                        in_idx,
                                                        out_idx,
                                                    );
                                                }
                                            } else {
                                                in_idx = in_next.offset_from(in_ptr_start) as usize;
                                                out_idx =
                                                    out_next.offset_from(out_ptr_start) as usize;
                                                return (DecompressResult::BadData, in_idx, out_idx);
                                            }
                                        }

                                        let saved_bitbuf = bitbuf;
                                        let total_bits = entry & 0xFF;
                                        bitbuf >>= total_bits;
                                        bitsleft -= total_bits;

                                        let mut offset = (entry >> 16) as usize;
                                        let len = (entry >> 8) & 0xFF;
                                        let extra_bits = total_bits - len;
                                        offset += _bzhi_u64(saved_bitbuf >> len, extra_bits) as usize;

                                        let current_out_idx =
                                            out_next.offset_from(out_ptr_start) as usize;
                                        if offset > current_out_idx {
                                            in_idx = in_next.offset_from(in_ptr_start) as usize;
                                            return (
                                                DecompressResult::BadData,
                                                in_idx,
                                                current_out_idx,
                                            );
                                        }

                                        let src = out_next.sub(offset);
                                        if offset >= 16 && length <= 16 {
                                            let v = _mm_loadu_si128(src as *const __m128i);
                                            _mm_storeu_si128(out_next as *mut __m128i, v);
                                        } else {
                                            $copy_fn(out_next, src, offset, length);
                                        }
                                        out_next = out_next.add(length);
                                    }
                                }

                                // Always sync cursors after loop exit, including EOB right after a refill.
                                in_idx = in_next.offset_from(in_ptr_start) as usize;
                                out_idx = out_next.offset_from(out_ptr_start) as usize;
                            }
                        }

                        if !eob_found {
                            d.bitbuf = bitbuf;
                            d.bitsleft = bitsleft;
                            d.state = crate::decompress::DecompressorState::BlockBody;

                            let res = unsafe {
                                d.decompress_huffman_block_ptr(
                                    input,
                                    &mut in_idx,
                                    out_ptr,
                                    out_len,
                                    &mut out_idx,
                                )
                            };

                            bitbuf = d.bitbuf;
                            bitsleft = d.bitsleft;

                            if res != DecompressResult::Success {
                                return (res, in_idx, out_idx);
                            }
                        }
                    }
                    _ => return (DecompressResult::BadData, 0, 0),
                }
            }
            // Whole prefetched bytes after the final block belong to the caller.
            (
                DecompressResult::Success,
                in_idx - (bitsleft / 8) as usize,
                out_idx,
            )
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
define_decompress_bmi2_fn!(
    decompress_bmi2_ptr,
    copy_match_bmi2,
    enable = "bmi2,ssse3,sse4.1"
);

#[cfg(target_arch = "x86_64")]
define_decompress_bmi2_fn!(
    decompress_bmi2_avx2_ptr,
    copy_match_bmi2_avx2,
    enable = "avx2,bmi2,ssse3,sse4.1"
);
