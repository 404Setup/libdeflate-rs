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
    HUFFDEC_END_OF_BLOCK, HUFFDEC_SUBTABLE_POINTER, LITLEN_TABLEBITS, OFFSET_TABLEBITS,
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

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx2",
        target_feature = "bmi2",
        target_feature = "ssse3",
        target_feature = "sse4.1"
    ))
))]
#[inline(never)]
#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn copy_match_bmi2(out_next: *mut u8, src: *const u8, offset: usize, length: usize) {
    unsafe { copy_match_bmi2_body!(out_next, src, offset, length, false) };
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,bmi2,ssse3,sse4.1")]
unsafe fn copy_match_bmi2_avx2(out_next: *mut u8, src: *const u8, offset: usize, length: usize) {
    unsafe { copy_match_bmi2_body!(out_next, src, offset, length, true) };
}

#[cfg(target_arch = "x86_64")]
const _: () = assert!(OFFSET_TABLEBITS == 8);

#[cfg(target_arch = "x86_64")]
macro_rules! define_decompress_bmi2_fn {
    ($fn_name:ident, $fast_fn:ident, $copy_fn:ident, $($feat:tt)*) => {
        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        #[target_feature($($feat)*)]
        unsafe fn $fast_fn<const FIXED_LITLEN_BITS: bool>(
            d: *const Decompressor,
            mut in_next: *const u8,
            in_fast_end: *const u8,
            out_ptr: *mut u8,
            mut out_next: *mut u8,
            out_fast_end: *mut u8,
            mut bitbuf: u64,
            mut bitsleft: u32,
        ) -> (u8, *const u8, *mut u8, u64, u32) {
            unsafe {
            // 0 = continue (slow path), 1 = EOB found, 2 = BadData
            let litlen_table = (*d).litlen_decode_table.as_ptr();
            let offset_table = (*d).offset_decode_table.as_ptr();
            let litlen_mask = if FIXED_LITLEN_BITS {
                (1usize << LITLEN_TABLEBITS) - 1
            } else {
                (1usize << (*d).litlen_tablebits) - 1
            };

            // Reserve 276 output bytes: up to 1 literal + 258-byte max match + 15-byte 16B copy overshoot.
            // (And 2 literals write at most 2 bytes before the bounds check.)
            // `in_fast_end` reserves 24 input bytes so subtable + end-of-match 8-byte refills never overread.
            if in_next > in_fast_end || out_next > out_fast_end {
                return (0, in_next, out_next, bitbuf, bitsleft);
            }
            debug_assert!(bitsleft < 64);
            let word = u64::from_le((in_next as *const u64).read_unaligned());
            bitbuf |= word << bitsleft;
            in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
            bitsleft |= 56;
            let mut entry = *litlen_table.add((bitbuf as usize) & litlen_mask);

            loop {
                // At loop top: bitsleft >= 56, in_next <= in_fast_end, out_next <= out_fast_end,
                // and `entry` is already prefetched from `litlen_table`.
                if (entry as i32) < 0 {
                    bitbuf >>= entry as u8;
                    bitsleft -= entry & 0xFF;
                    *out_next = (entry >> 16) as u8;
                    out_next = out_next.add(1);

                    entry = *litlen_table.add((bitbuf as usize) & litlen_mask);
                    if (entry as i32) < 0 {
                        bitbuf >>= entry as u8;
                        bitsleft -= entry & 0xFF;
                        *out_next = (entry >> 16) as u8;
                        out_next = out_next.add(1);

                        entry = *litlen_table.add((bitbuf as usize) & litlen_mask);
                        if (entry as i32) < 0 {
                            bitbuf >>= entry as u8;
                            bitsleft -= entry & 0xFF;
                            *out_next = (entry >> 16) as u8;
                            out_next = out_next.add(1);

                            entry = *litlen_table.add((bitbuf as usize) & litlen_mask);
                            if (entry as i32) < 0 {
                                bitbuf >>= entry as u8;
                                bitsleft -= entry & 0xFF;
                                *out_next = (entry >> 16) as u8;
                                out_next = out_next.add(1);
                            }
                        }

                        if in_next > in_fast_end || out_next > out_fast_end {
                            break;
                        }
                        let word = u64::from_le((in_next as *const u64).read_unaligned());
                        bitbuf |= word << bitsleft;
                        in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                        bitsleft |= 56;
                        entry = *litlen_table.add((bitbuf as usize) & litlen_mask);
                        continue;
                    }
                }

                if (entry as i16) < 0 {
                    if entry & HUFFDEC_END_OF_BLOCK != 0 {
                        bitbuf >>= entry as u8;
                        bitsleft -= entry & 0xFF;
                        return (1, in_next, out_next, bitbuf, bitsleft);
                    }
                    if entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                        let main_bits = entry & 0xFF;
                        bitbuf >>= main_bits;
                        bitsleft -= main_bits;
                        // Refill here so subtable match (<= 9 extra+sub bits) always leaves >= 47 bits for offset.
                        let word = u64::from_le((in_next as *const u64).read_unaligned());
                        bitbuf |= word << bitsleft;
                        in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                        bitsleft |= 56;

                        let subtable_idx = (entry >> 16) as usize;
                        let subtable_bits = (entry >> 8) & 0x3F;
                        let sub_idx = _bzhi_u64(bitbuf, subtable_bits) as usize;
                        entry = *litlen_table.add(subtable_idx + sub_idx);
                        if (entry as i16) < 0 {
                            if entry & HUFFDEC_END_OF_BLOCK != 0 {
                                bitbuf >>= entry as u8;
                                bitsleft -= entry & 0xFF;
                                return (1, in_next, out_next, bitbuf, bitsleft);
                            }
                            return (2, in_next, out_next, bitbuf, bitsleft);
                        }
                        if (entry as i32) < 0 {
                            bitbuf >>= entry as u8;
                            bitsleft -= entry & 0xFF;
                            *out_next = (entry >> 16) as u8;
                            out_next = out_next.add(1);
                            if in_next > in_fast_end || out_next > out_fast_end {
                                break;
                            }
                            let word = u64::from_le((in_next as *const u64).read_unaligned());
                            bitbuf |= word << bitsleft;
                            in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                            bitsleft |= 56;
                            entry = *litlen_table.add((bitbuf as usize) & litlen_mask);
                            continue;
                        }
                    } else {
                        return (2, in_next, out_next, bitbuf, bitsleft);
                    }
                }

                // Compute length and start offset table lookup in parallel; bitsleft >= 29 is guaranteed
                // (56 - 11 - 16 = 29 for 1 literal + main-table match; subtable refilled to >= 56).
                let saved_bitbuf = bitbuf;
                let total_bits = entry & 0xFF;
                bitbuf >>= total_bits;
                bitsleft -= total_bits;

                let mut off_entry = *offset_table.add((bitbuf as u8) as usize);
                let len_base = (entry >> 16) as usize;
                let len_code_bits = (entry >> 8) & 0xFF;
                let length = len_base
                    + _bzhi_u64(saved_bitbuf >> len_code_bits, total_bits - len_code_bits) as usize;

                if (off_entry as i16) < 0 {
                    if off_entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                        let main_bits = off_entry & 0xFF;
                        bitbuf >>= main_bits;
                        bitsleft -= main_bits;
                        let subtable_idx = (off_entry >> 16) as usize;
                        let subtable_bits = (off_entry >> 8) & 0x3F;
                        let sub_idx = _bzhi_u64(bitbuf, subtable_bits) as usize;
                        off_entry = *offset_table.add(subtable_idx + sub_idx);
                        if (off_entry as i16) < 0 {
                            return (2, in_next, out_next, bitbuf, bitsleft);
                        }
                    } else {
                        return (2, in_next, out_next, bitbuf, bitsleft);
                    }
                }

                let off_total_bits = off_entry & 0xFF;
                let off_base = (off_entry >> 16) as usize;
                let off_code_bits = (off_entry >> 8) & 0xFF;
                let offset = off_base
                    + _bzhi_u64(bitbuf >> off_code_bits, off_total_bits - off_code_bits) as usize;
                bitbuf >>= off_total_bits;
                bitsleft -= off_total_bits;

                if offset > (out_next as usize) - (out_ptr as usize) {
                    return (2, in_next, out_next, bitbuf, bitsleft);
                }

                // Refill and prefetch next litlen entry BEFORE copying so L1 load latency overlaps the copy.
                let next_word = u64::from_le((in_next as *const u64).read_unaligned());
                bitbuf |= next_word << bitsleft;
                in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                bitsleft |= 56;
                let next_entry = *litlen_table.add((bitbuf as usize) & litlen_mask);

                let src = out_next.sub(offset);
                if offset >= 16 {
                    let v = _mm_loadu_si128(src as *const __m128i);
                    _mm_storeu_si128(out_next as *mut __m128i, v);
                    if length > 16 {
                        if offset < length && offset <= 64 && length > 32 {
                            $copy_fn(out_next, src, offset, length);
                        } else {
                            let mut i = 16;
                            while i < length {
                                let chunk = _mm_loadu_si128(src.add(i) as *const __m128i);
                                _mm_storeu_si128(out_next.add(i) as *mut __m128i, chunk);
                                i += 16;
                            }
                        }
                    }
                } else if offset >= 8 {
                    let a = (src as *const u64).read_unaligned();
                    (out_next as *mut u64).write_unaligned(a);
                    if length > 8 {
                        if length <= 16 {
                            let b = (src.add(8) as *const u64).read_unaligned();
                            (out_next.add(8) as *mut u64).write_unaligned(b);
                        } else {
                            $copy_fn(out_next, src, offset, length);
                        }
                    }
                } else if offset >= length {
                    if length == 3 {
                        *out_next = *src;
                        *out_next.add(1) = *src.add(1);
                        *out_next.add(2) = *src.add(2);
                    } else {
                        let a = (src as *const u32).read_unaligned();
                        let b = (src.add(length - 4) as *const u32).read_unaligned();
                        (out_next as *mut u32).write_unaligned(a);
                        (out_next.add(length - 4) as *mut u32).write_unaligned(b);
                    }
                } else if offset == 1 && length <= 16 {
                    let pat = (*src as u64).wrapping_mul(0x0101_0101_0101_0101);
                    (out_next as *mut u64).write_unaligned(pat);
                    if length > 8 {
                        (out_next.add(8) as *mut u64).write_unaligned(pat);
                    }
                } else {
                    $copy_fn(out_next, src, offset, length);
                }
                out_next = out_next.add(length);

                if in_next > in_fast_end || out_next > out_fast_end {
                    break;
                }
                entry = next_entry;
            }
            (0, in_next, out_next, bitbuf, bitsleft)
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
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
                    return (DecompressResult::ShortInput, in_idx, out_idx);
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
                        if len > in_len - in_idx {
                            return (DecompressResult::BadData, 0, 0);
                        }
                        if len > out_len - out_idx {
                            return (DecompressResult::InsufficientSpace, 0, 0);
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
                        if in_len >= 24 && out_len >= 276 {
                            unsafe {
                                let in_ptr_start = input.as_ptr();
                                let in_fast_end = in_ptr_start.add(in_len - 24);
                                let in_next = in_ptr_start.add(in_idx);
                                let out_fast_end = out_ptr.add(out_len - 276);
                                let out_next = out_ptr.add(out_idx);

                                let (status, new_in, new_out, new_bitbuf, new_bitsleft) =
                                    if d.litlen_tablebits == LITLEN_TABLEBITS {
                                        $fast_fn::<true>(
                                            d,
                                            in_next,
                                            in_fast_end,
                                            out_ptr,
                                            out_next,
                                            out_fast_end,
                                            bitbuf,
                                            bitsleft,
                                        )
                                    } else {
                                        $fast_fn::<false>(
                                            d,
                                            in_next,
                                            in_fast_end,
                                            out_ptr,
                                            out_next,
                                            out_fast_end,
                                            bitbuf,
                                            bitsleft,
                                        )
                                    };
                                in_idx = new_in.offset_from(in_ptr_start) as usize;
                                out_idx = new_out.offset_from(out_ptr) as usize;
                                bitbuf = new_bitbuf;
                                bitsleft = new_bitsleft;
                                if status == 2 {
                                    return (DecompressResult::BadData, in_idx, out_idx);
                                }
                                eob_found = status == 1;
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

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx2",
        target_feature = "bmi2",
        target_feature = "ssse3",
        target_feature = "sse4.1"
    ))
))]
define_decompress_bmi2_fn!(
    decompress_bmi2_ptr,
    decompress_fast_loop_bmi2,
    copy_match_bmi2,
    enable = "bmi2,ssse3,sse4.1"
);

#[cfg(target_arch = "x86_64")]
define_decompress_bmi2_fn!(
    decompress_bmi2_avx2_ptr,
    decompress_fast_loop_bmi2_avx2,
    copy_match_bmi2_avx2,
    enable = "avx2,bmi2,ssse3,sse4.1"
);
