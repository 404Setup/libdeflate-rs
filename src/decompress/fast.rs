use super::block::copy_match_scalar;
use super::tables::*;
use super::{DecompressResult, Decompressor, DecompressorState, refill_bits};
use crate::common::*;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128", target_endian = "little")
))]
const SMALL_OFFSET_SHUFFLE: [[u8; 16]; 16] = {
    let mut table = [[0u8; 16]; 16];
    let mut offset = 1;
    while offset < 16 {
        let mut i = 0;
        while i < 16 {
            let k = i % offset;
            table[offset][i] = if offset < 8 || k < 8 {
                k as u8
            } else {
                (k + 16 - offset) as u8
            };
            i += 1;
        }
        offset += 1;
    }
    table
};

/// Loads strictly `offset` initialized bytes (for `offset` in `3, 5, 6, 7, 9..=15`)
/// matching `SMALL_OFFSET_SHUFFLE[offset]`.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128", target_endian = "little")
))]
#[inline(always)]
unsafe fn load_small_offset_pair(src: *const u8, offset: usize) -> (u64, u64) {
    unsafe {
        if offset < 8 {
            let lo = match offset {
                3 => ((src as *const u16).read_unaligned() as u64) | ((*src.add(2) as u64) << 16),
                5 => ((src as *const u32).read_unaligned() as u64) | ((*src.add(4) as u64) << 32),
                6 => {
                    ((src as *const u32).read_unaligned() as u64)
                        | (((src.add(4) as *const u16).read_unaligned() as u64) << 32)
                }
                7 => {
                    ((src as *const u32).read_unaligned() as u64)
                        | (((src.add(4) as *const u16).read_unaligned() as u64) << 32)
                        | ((*src.add(6) as u64) << 48)
                }
                _ => unreachable!(),
            };
            (lo, 0)
        } else {
            let lo = (src as *const u64).read_unaligned();
            let hi = (src.add(offset - 8) as *const u64).read_unaligned();
            (lo, hi)
        }
    }
}

/// Fast match copy specialized for AArch64 NEON, WASM SIMD128, and non-BMI2 x86_64 SSE2.
///
/// # Safety
///
/// `out_next - offset .. out_next` must be initialized and `out_next .. out_next + length`
/// must be valid for writes.
#[inline(always)]
unsafe fn copy_match_fast(out_next: *mut u8, offset: usize, length: usize) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        let src = out_next.sub(offset);
        if offset >= length {
            if length >= 32 {
                let mut i = 0;
                while i + 32 < length {
                    let v0 = vld1q_u8(src.add(i));
                    let v1 = vld1q_u8(src.add(i + 16));
                    vst1q_u8(out_next.add(i), v0);
                    vst1q_u8(out_next.add(i + 16), v1);
                    i += 32;
                }
                let t0 = vld1q_u8(src.add(length - 32));
                let t1 = vld1q_u8(src.add(length - 16));
                vst1q_u8(out_next.add(length - 32), t0);
                vst1q_u8(out_next.add(length - 16), t1);
                return;
            }
            if length >= 16 {
                let v0 = vld1q_u8(src);
                let v1 = vld1q_u8(src.add(length - 16));
                vst1q_u8(out_next, v0);
                vst1q_u8(out_next.add(length - 16), v1);
                return;
            }
            if length >= 8 {
                let a = (src as *const u64).read_unaligned();
                let b = (src.add(length - 8) as *const u64).read_unaligned();
                (out_next as *mut u64).write_unaligned(a);
                (out_next.add(length - 8) as *mut u64).write_unaligned(b);
                return;
            }
            if length >= 4 {
                let a = (src as *const u32).read_unaligned();
                let b = (src.add(length - 4) as *const u32).read_unaligned();
                (out_next as *mut u32).write_unaligned(a);
                (out_next.add(length - 4) as *mut u32).write_unaligned(b);
                return;
            }
            std::ptr::copy_nonoverlapping(src, out_next, length);
            return;
        }
        if offset == 1 || offset == 2 || offset == 4 || offset == 8 {
            let v = match offset {
                1 => vdupq_n_u8(*src),
                2 => vreinterpretq_u8_u16(vdupq_n_u16((src as *const u16).read_unaligned())),
                4 => vreinterpretq_u8_u32(vdupq_n_u32((src as *const u32).read_unaligned())),
                _ => vreinterpretq_u8_u64(vdupq_n_u64((src as *const u64).read_unaligned())),
            };
            let mut i = 0;
            while i + 64 <= length {
                vst1q_u8(out_next.add(i), v);
                vst1q_u8(out_next.add(i + 16), v);
                vst1q_u8(out_next.add(i + 32), v);
                vst1q_u8(out_next.add(i + 48), v);
                i += 64;
            }
            while i + 16 <= length {
                vst1q_u8(out_next.add(i), v);
                i += 16;
            }
            if i < length {
                let tail_bytes = vreinterpretq_u64_u8(v);
                let lo = vgetq_lane_u64::<0>(tail_bytes);
                let rem = length - i;
                if rem >= 8 {
                    (out_next.add(i) as *mut u64).write_unaligned(lo);
                    i += 8;
                }
                let pat_bytes = lo.to_ne_bytes();
                let mut k = 0;
                while i + k < length {
                    *out_next.add(i + k) = pat_bytes[k];
                    k += 1;
                }
            }
            return;
        }
        #[cfg(target_endian = "little")]
        if offset < 16 && length >= 16 {
            let (lo, hi) = load_small_offset_pair(src, offset);
            let raw = vreinterpretq_u8_u64(vsetq_lane_u64::<1>(hi, vdupq_n_u64(lo)));
            let idx = vld1q_u8(SMALL_OFFSET_SHUFFLE.get_unchecked(offset).as_ptr());
            let pat = vqtbl1q_u8(raw, idx);
            let mut copied = 0;
            while copied + 16 <= length {
                vst1q_u8(out_next.add(copied), pat);
                copied += offset;
            }
            if copied < length {
                let rem = length - copied;
                if rem >= 8 {
                    let lo64 = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(pat));
                    (out_next.add(copied) as *mut u64).write_unaligned(lo64);
                    copied += 8;
                    if copied < length {
                        let hi64 = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(pat));
                        let bytes = hi64.to_ne_bytes();
                        let mut k = 0;
                        while copied + k < length {
                            *out_next.add(copied + k) = bytes[k];
                            k += 1;
                        }
                    }
                } else {
                    let lo64 = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(pat));
                    let bytes = lo64.to_ne_bytes();
                    let mut k = 0;
                    while copied + k < length {
                        *out_next.add(copied + k) = bytes[k];
                        k += 1;
                    }
                }
            }
            return;
        }
        if offset >= 16 {
            let mut i = 0;
            while i + 16 <= length {
                let v = vld1q_u8(src.add(i));
                vst1q_u8(out_next.add(i), v);
                i += 16;
            }
            if i < length {
                std::ptr::copy_nonoverlapping(src.add(i), out_next.add(i), length - i);
            }
            return;
        }
        copy_match_scalar(out_next, offset, length);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let src = out_next.sub(offset);
        if offset >= length {
            if length >= 32 {
                let mut i = 0;
                while i + 32 < length {
                    let v0 = v128_load(src.add(i) as *const v128);
                    let v1 = v128_load(src.add(i + 16) as *const v128);
                    v128_store(out_next.add(i) as *mut v128, v0);
                    v128_store(out_next.add(i + 16) as *mut v128, v1);
                    i += 32;
                }
                let t0 = v128_load(src.add(length - 32) as *const v128);
                let t1 = v128_load(src.add(length - 16) as *const v128);
                v128_store(out_next.add(length - 32) as *mut v128, t0);
                v128_store(out_next.add(length - 16) as *mut v128, t1);
                return;
            }
            if length >= 16 {
                let v0 = v128_load(src as *const v128);
                let v1 = v128_load(src.add(length - 16) as *const v128);
                v128_store(out_next as *mut v128, v0);
                v128_store(out_next.add(length - 16) as *mut v128, v1);
                return;
            }
            if length >= 8 {
                let a = (src as *const u64).read_unaligned();
                let b = (src.add(length - 8) as *const u64).read_unaligned();
                (out_next as *mut u64).write_unaligned(a);
                (out_next.add(length - 8) as *mut u64).write_unaligned(b);
                return;
            }
            if length >= 4 {
                let a = (src as *const u32).read_unaligned();
                let b = (src.add(length - 4) as *const u32).read_unaligned();
                (out_next as *mut u32).write_unaligned(a);
                (out_next.add(length - 4) as *mut u32).write_unaligned(b);
                return;
            }
            std::ptr::copy_nonoverlapping(src, out_next, length);
            return;
        }
        if offset == 1 || offset == 2 || offset == 4 || offset == 8 {
            let v = match offset {
                1 => u8x16_splat(*src),
                2 => u16x8_splat((src as *const u16).read_unaligned()),
                4 => u32x4_splat((src as *const u32).read_unaligned()),
                _ => u64x2_splat((src as *const u64).read_unaligned()),
            };
            let mut i = 0;
            while i + 64 <= length {
                v128_store(out_next.add(i) as *mut v128, v);
                v128_store(out_next.add(i + 16) as *mut v128, v);
                v128_store(out_next.add(i + 32) as *mut v128, v);
                v128_store(out_next.add(i + 48) as *mut v128, v);
                i += 64;
            }
            while i + 16 <= length {
                v128_store(out_next.add(i) as *mut v128, v);
                i += 16;
            }
            if i < length {
                let lo = u64x2_extract_lane::<0>(v);
                let rem = length - i;
                if rem >= 8 {
                    (out_next.add(i) as *mut u64).write_unaligned(lo);
                    i += 8;
                }
                let pat_bytes = lo.to_ne_bytes();
                let mut k = 0;
                while i + k < length {
                    *out_next.add(i + k) = pat_bytes[k];
                    k += 1;
                }
            }
            return;
        }
        #[cfg(target_endian = "little")]
        if offset < 16 && length >= 16 {
            let (lo, hi) = load_small_offset_pair(src, offset);
            let raw = u64x2(lo, hi);
            let idx = v128_load(SMALL_OFFSET_SHUFFLE.get_unchecked(offset).as_ptr() as *const v128);
            let pat = u8x16_swizzle(raw, idx);
            let mut copied = 0;
            while copied + 16 <= length {
                v128_store(out_next.add(copied) as *mut v128, pat);
                copied += offset;
            }
            if copied < length {
                let rem = length - copied;
                let lo64 = u64x2_extract_lane::<0>(pat);
                if rem >= 8 {
                    (out_next.add(copied) as *mut u64).write_unaligned(lo64);
                    copied += 8;
                    if copied < length {
                        let hi64 = u64x2_extract_lane::<1>(pat);
                        let bytes = hi64.to_ne_bytes();
                        let mut k = 0;
                        while copied + k < length {
                            *out_next.add(copied + k) = bytes[k];
                            k += 1;
                        }
                    }
                } else {
                    let bytes = lo64.to_ne_bytes();
                    let mut k = 0;
                    while copied + k < length {
                        *out_next.add(copied + k) = bytes[k];
                        k += 1;
                    }
                }
            }
            return;
        }
        if offset >= 16 {
            let mut i = 0;
            while i + 16 <= length {
                let v = v128_load(src.add(i) as *const v128);
                v128_store(out_next.add(i) as *mut v128, v);
                i += 16;
            }
            if i < length {
                std::ptr::copy_nonoverlapping(src.add(i), out_next.add(i), length - i);
            }
            return;
        }
        copy_match_scalar(out_next, offset, length);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(all(target_arch = "aarch64", target_feature = "neon")),
        not(all(target_arch = "wasm32", target_feature = "simd128"))
    ))]
    unsafe {
        use core::arch::x86_64::*;
        let src = out_next.sub(offset);
        if offset >= length {
            if length >= 16 {
                let mut i = 0;
                while i + 16 < length {
                    let v = _mm_loadu_si128(src.add(i) as *const __m128i);
                    _mm_storeu_si128(out_next.add(i) as *mut __m128i, v);
                    i += 16;
                }
                let t = _mm_loadu_si128(src.add(length - 16) as *const __m128i);
                _mm_storeu_si128(out_next.add(length - 16) as *mut __m128i, t);
                return;
            }
            if length >= 8 {
                let a = (src as *const u64).read_unaligned();
                let b = (src.add(length - 8) as *const u64).read_unaligned();
                (out_next as *mut u64).write_unaligned(a);
                (out_next.add(length - 8) as *mut u64).write_unaligned(b);
                return;
            }
            std::ptr::copy_nonoverlapping(src, out_next, length);
            return;
        }
        if offset == 1 || offset == 2 || offset == 4 || offset == 8 {
            let v = match offset {
                1 => _mm_set1_epi8(*src as i8),
                2 => _mm_set1_epi16((src as *const u16).read_unaligned() as i16),
                4 => _mm_set1_epi32((src as *const u32).read_unaligned() as i32),
                _ => _mm_set1_epi64x((src as *const u64).read_unaligned() as i64),
            };
            let mut i = 0;
            while i + 64 <= length {
                _mm_storeu_si128(out_next.add(i) as *mut __m128i, v);
                _mm_storeu_si128(out_next.add(i + 16) as *mut __m128i, v);
                _mm_storeu_si128(out_next.add(i + 32) as *mut __m128i, v);
                _mm_storeu_si128(out_next.add(i + 48) as *mut __m128i, v);
                i += 64;
            }
            while i + 16 <= length {
                _mm_storeu_si128(out_next.add(i) as *mut __m128i, v);
                i += 16;
            }
            if i < length {
                let lo = _mm_cvtsi128_si64(v) as u64;
                if length - i >= 8 {
                    (out_next.add(i) as *mut u64).write_unaligned(lo);
                    i += 8;
                }
                let bytes = lo.to_ne_bytes();
                let mut k = 0;
                while i + k < length {
                    *out_next.add(i + k) = bytes[k];
                    k += 1;
                }
            }
            return;
        }
        if offset >= 16 {
            let mut i = 0;
            while i + 16 <= length {
                let v = _mm_loadu_si128(src.add(i) as *const __m128i);
                _mm_storeu_si128(out_next.add(i) as *mut __m128i, v);
                i += 16;
            }
            if i < length {
                std::ptr::copy_nonoverlapping(src.add(i), out_next.add(i), length - i);
            }
            return;
        }
        copy_match_scalar(out_next, offset, length);
    }

    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    unsafe {
        copy_match_scalar(out_next, offset, length);
    }
}

/// Portable fast one-shot DEFLATE decoder for non-BMI2 targets (AArch64, WASM, RISC-V,
/// and baseline x86/x86_64). Uses register-resident cursors, branchless 8-byte refills,
/// and a 4-literal unrolled fast path, handing off block tails to the checked path.
///
/// # Safety
///
/// `out_ptr` must be valid for writes of `out_len` bytes.
pub(crate) unsafe fn decompress_fast_ptr(
    d: &mut Decompressor,
    input: &[u8],
    out_ptr: *mut u8,
    out_len: usize,
) -> (DecompressResult, usize, usize) {
    let mut out_idx = 0usize;
    let mut in_idx = 0usize;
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
                if in_len >= 15 && out_len >= 261 {
                    unsafe {
                        let in_ptr_start = input.as_ptr();
                        let in_fast_end = in_ptr_start.add(in_len - 15);
                        let mut in_next = in_ptr_start.add(in_idx);
                        let out_ptr_start = out_ptr;
                        let out_fast_end = out_ptr_start.add(out_len - 261);
                        let mut out_next = out_ptr_start.add(out_idx);

                        let litlen_tablemask = (1usize << d.litlen_tablebits) - 1;
                        let offset_tablemask = (1usize << OFFSET_TABLEBITS) - 1;
                        let litlen_table = d.litlen_decode_table.as_ptr();
                        let offset_table = d.offset_decode_table.as_ptr();

                        // Reserve 258 output bytes for a max match plus 3 bytes for unrolled literals.
                        while in_next <= in_fast_end && out_next <= out_fast_end {
                            debug_assert!(bitsleft < 64);
                            let word = u64::from_le((in_next as *const u64).read_unaligned());
                            bitbuf |= word << bitsleft;
                            in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                            bitsleft |= 56;

                            let mut entry = *litlen_table.add((bitbuf as usize) & litlen_tablemask);

                            if (entry as i32) < 0 {
                                let tb1 = entry & 0xFF;
                                bitbuf >>= tb1;
                                bitsleft -= tb1;
                                *out_next = (entry >> 16) as u8;
                                out_next = out_next.add(1);

                                entry = *litlen_table.add((bitbuf as usize) & litlen_tablemask);
                                if (entry as i32) < 0 {
                                    let tb2 = entry & 0xFF;
                                    bitbuf >>= tb2;
                                    bitsleft -= tb2;
                                    *out_next = (entry >> 16) as u8;
                                    out_next = out_next.add(1);

                                    entry = *litlen_table.add((bitbuf as usize) & litlen_tablemask);
                                    if (entry as i32) < 0 {
                                        let tb3 = entry & 0xFF;
                                        bitbuf >>= tb3;
                                        bitsleft -= tb3;
                                        *out_next = (entry >> 16) as u8;
                                        out_next = out_next.add(1);

                                        entry =
                                            *litlen_table.add((bitbuf as usize) & litlen_tablemask);
                                        if (entry as i32) < 0 {
                                            let tb4 = entry & 0xFF;
                                            bitbuf >>= tb4;
                                            bitsleft -= tb4;
                                            *out_next = (entry >> 16) as u8;
                                            out_next = out_next.add(1);
                                            continue;
                                        }
                                    }
                                        // Fall through with the already-fetched non-literal entry.
                                        // Refill lazily right before offset lookup when bitsleft < 28.
                                    }
                                }

                                let mut is_subtable_lit = false;
                                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                        if entry & HUFFDEC_END_OF_BLOCK != 0 {
                                            bitbuf >>= entry & 0xFF;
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
                                            let sub_mask = (1usize << subtable_bits) - 1;
                                            entry = *litlen_table
                                                .add(subtable_idx + ((bitbuf as usize) & sub_mask));
                                            if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                                if entry & HUFFDEC_END_OF_BLOCK != 0 {
                                                    bitbuf >>= entry & 0xFF;
                                                    bitsleft -= entry & 0xFF;
                                                    eob_found = true;
                                                    break;
                                                }
                                                in_idx = in_next.offset_from(in_ptr_start) as usize;
                                                out_idx =
                                                    out_next.offset_from(out_ptr_start) as usize;
                                                return (DecompressResult::BadData, in_idx, out_idx);
                                            }
                                            is_subtable_lit = (entry as i32) < 0;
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

                                    if is_subtable_lit {
                                        *out_next = (entry >> 16) as u8;
                                        out_next = out_next.add(1);
                                    } else {
                                        let mut length = (entry >> 16) as usize;
                                        let len = (entry >> 8) & 0xFF;
                                        let extra_bits = total_bits - len;
                                        length += ((saved_bitbuf >> len) as usize)
                                            & ((1usize << extra_bits) - 1);

                                        if bitsleft < 28 {
                                            let word = u64::from_le(
                                                (in_next as *const u64).read_unaligned(),
                                            );
                                            bitbuf |= word << bitsleft;
                                            in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                                            bitsleft |= 56;
                                        }

                                        let mut off_entry =
                                            *offset_table.add((bitbuf as usize) & offset_tablemask);

                                        if off_entry & HUFFDEC_EXCEPTIONAL != 0 {
                                            if off_entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                                                let main_bits = off_entry & 0xFF;
                                                bitbuf >>= main_bits;
                                                bitsleft -= main_bits;
                                                let subtable_idx = (off_entry >> 16) as usize;
                                                let subtable_bits = (off_entry >> 8) & 0x3F;
                                                let sub_mask = (1usize << subtable_bits) - 1;
                                                off_entry = *offset_table.add(
                                                    subtable_idx + ((bitbuf as usize) & sub_mask),
                                                );
                                                if off_entry & HUFFDEC_EXCEPTIONAL != 0 {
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

                                        let saved_off = bitbuf;
                                        let total_off_bits = off_entry & 0xFF;
                                        bitbuf >>= total_off_bits;
                                        bitsleft -= total_off_bits;

                                        let mut offset = (off_entry >> 16) as usize;
                                        let off_len = (off_entry >> 8) & 0xFF;
                                        let extra_off_bits = total_off_bits - off_len;
                                        offset += ((saved_off >> off_len) as usize)
                                            & ((1usize << extra_off_bits) - 1);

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

                                        if offset >= 8 && length <= 16 {
                                            let src = out_next.sub(offset);
                                            let a = (src as *const u64).read_unaligned();
                                            (out_next as *mut u64).write_unaligned(a);
                                            if length > 8 {
                                                let b =
                                                    (src.add(8) as *const u64).read_unaligned();
                                                (out_next.add(8) as *mut u64).write_unaligned(b);
                                            }
                                        } else if offset == 1 && length <= 16 {
                                            let pat = (*out_next.sub(1) as u64)
                                                .wrapping_mul(0x0101_0101_0101_0101);
                                            (out_next as *mut u64).write_unaligned(pat);
                                            if length > 8 {
                                                (out_next.add(8) as *mut u64).write_unaligned(pat);
                                            }
                                        } else {
                                            copy_match_fast(out_next, offset, length);
                                        }
                                        out_next = out_next.add(length);
                                    }
                                }

                        in_idx = in_next.offset_from(in_ptr_start) as usize;
                        out_idx = out_next.offset_from(out_ptr_start) as usize;
                    }
                }

                if !eob_found {
                    d.bitbuf = bitbuf;
                    d.bitsleft = bitsleft;
                    d.state = DecompressorState::BlockBody;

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

    (
        DecompressResult::Success,
        in_idx - (bitsleft / 8) as usize,
        out_idx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::{CompressResult, Compressor, FlushMode};
    use std::mem::MaybeUninit;

    #[test]
    fn test_fast_decoder_roundtrip_and_trailing_bytes() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let words: [&[u8]; 6] = [
            b"hello world ",
            b"portable fast loop ",
            b"aarch64 neon copy ",
            b"deflate huffman ",
            b"streaming decoder ",
            b"abcdefghij",
        ];
        let mut data = Vec::with_capacity(64 * 1024);
        while data.len() < 64 * 1024 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let w = words[(s as usize) % words.len()];
            let n = w.len().min(64 * 1024 - data.len());
            data.extend_from_slice(&w[..n]);
        }

        for level in [0, 1, 6, 10] {
            let mut comp = Compressor::new(level);
            let bound = Compressor::deflate_compress_bound(data.len());
            let mut cbuf = vec![MaybeUninit::uninit(); bound];
            let (cres, csz, _) = comp.compress(&data, &mut cbuf, FlushMode::Finish);
            assert_eq!(cres, CompressResult::Success);
            let mut compressed =
                unsafe { std::slice::from_raw_parts(cbuf.as_ptr() as *const u8, csz).to_vec() };
            compressed.extend_from_slice(&[0xA5; 32]);

            let mut dec = Decompressor::new();
            let mut out = vec![0u8; data.len()];
            let (dres, consumed, produced) =
                unsafe { decompress_fast_ptr(&mut dec, &compressed, out.as_mut_ptr(), out.len()) };
            assert_eq!(dres, DecompressResult::Success, "level={level}");
            assert_eq!(consumed, csz, "level={level}");
            assert_eq!(produced, data.len(), "level={level}");
            assert_eq!(out, data, "level={level}");
        }
    }

    #[test]
    fn test_copy_match_fast_all_offsets_and_lengths() {
        let mut buf = vec![0u8; 512];
        let mut expected = vec![0u8; 512];
        for offset in 1usize..=65 {
            for length in 3usize..=258 {
                let prefix = offset + 32;
                for i in 0..prefix {
                    let b = (i.wrapping_mul(37) ^ offset) as u8;
                    buf[i] = b;
                    expected[i] = b;
                }
                for i in 0..length {
                    expected[prefix + i] = expected[prefix + i - offset];
                }
                unsafe {
                    copy_match_fast(buf.as_mut_ptr().add(prefix), offset, length);
                }
                assert_eq!(
                    &buf[..prefix + length],
                    &expected[..prefix + length],
                    "offset={offset} length={length}"
                );
            }
        }
    }

    #[test]
    fn test_fast_decoder_rejects_bad_backref() {
        let mut out = vec![0u8; 1024];
        let mut dec = Decompressor::new();
        let mut stream_bits = Vec::<u8>::new();
        let push_lsb = |bits: &mut Vec<u8>, val: u32, n: u32| {
            for i in 0..n {
                bits.push(((val >> i) & 1) as u8);
            }
        };
        let push_huff = |bits: &mut Vec<u8>, code: u32, n: u32| {
            for i in (0..n).rev() {
                bits.push(((code >> i) & 1) as u8);
            }
        };
        push_lsb(&mut stream_bits, 3, 3); // final static block
        push_huff(&mut stream_bits, 0b00110000 + b'A' as u32, 8);
        push_huff(&mut stream_bits, 0b00110000 + b'B' as u32, 8);
        push_huff(&mut stream_bits, 1, 7); // sym 257 (length 3)
        push_huff(&mut stream_bits, 4, 5); // offset slot 4 (base 5)
        push_lsb(&mut stream_bits, 0, 1); // extra bit 0 -> offset 5 > 2
        push_huff(&mut stream_bits, 0, 7); // EOB
        let mut stream: Vec<u8> = stream_bits
            .chunks(8)
            .map(|c| c.iter().enumerate().fold(0u8, |b, (i, &bit)| b | (bit << i)))
            .collect();
        stream.resize(stream.len() + 32, 0);
        assert_eq!(
            unsafe { decompress_fast_ptr(&mut dec, &stream, out.as_mut_ptr(), out.len()) }.0,
            DecompressResult::BadData
        );
    }
}
