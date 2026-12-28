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
    HUFFDEC_END_OF_BLOCK, HUFFDEC_EXCEPTIONAL, HUFFDEC_LITERAL, HUFFDEC_SUBTABLE_POINTER,
    OFFSET_TABLEBITS,
};
use crate::decompress::{
    DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN, DEFLATE_BLOCKTYPE_STATIC_HUFFMAN,
    DEFLATE_BLOCKTYPE_UNCOMPRESSED, DecompressResult, Decompressor, refill_bits,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn copy_match_bmi2(out_next: *mut u8, src: *const u8, offset: usize, length: usize) {
    unsafe {
        if offset >= 16 {
            let v = _mm_loadu_si128(src as *const __m128i);
            _mm_storeu_si128(out_next as *mut __m128i, v);
            if length > 16 {
                if offset >= length {
                    std::ptr::copy_nonoverlapping(src.add(16), out_next.add(16), length - 16);
                } else {
                    copy_match_offset_ge_16(out_next, src, v, offset, length);
                }
            }
        } else if offset >= length {
            std::ptr::copy_nonoverlapping(src, out_next, length);
        } else {
            match offset {
                1 => {
                    std::ptr::write_bytes(out_next, *src, length);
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
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,ssse3,sse4.1")]
pub unsafe fn decompress_bmi2_ptr(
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
                unsafe {
                    let in_ptr_start = input.as_ptr();
                    let in_ptr_end = in_ptr_start.add(in_len);
                    let mut in_next = in_ptr_start.add(in_idx);
                    let out_ptr_start = out_ptr;
                    let out_ptr_end = out_ptr_start.add(out_len);
                    let mut out_next = out_ptr_start.add(out_idx);

                    while in_ptr_end.offset_from(in_next) >= 15
                        && out_ptr_end.offset_from(out_next) >= 258
                    {
                        if bitsleft < 32 {
                            let word = u64::from_le((in_next as *const u64).read_unaligned());
                            bitbuf |= word << bitsleft;
                            in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                            bitsleft |= 56;
                        }

                        let table_idx = _bzhi_u64(bitbuf, d.litlen_tablebits as u32) as usize;
                        let mut entry = *d.litlen_decode_table.get_unchecked(table_idx);

                        let outer_saved_bitbuf = bitbuf;
                        let outer_saved_bitsleft = bitsleft;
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
                                entry =
                                    *d.litlen_decode_table.get_unchecked(subtable_idx + sub_idx);
                                if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                    if entry & HUFFDEC_END_OF_BLOCK != 0 {
                                        bitbuf >>= entry as u8;
                                        bitsleft -= entry & 0xFF;
                                        eob_found = true;
                                        break;
                                    }
                                    bitbuf = outer_saved_bitbuf;
                                    bitsleft = outer_saved_bitsleft;
                                    break;
                                }
                            } else {
                                break;
                            }
                        }

                        let saved_bitbuf = bitbuf;
                        let total_bits = entry & 0xFF;
                        if bitsleft < total_bits {
                            bitbuf = outer_saved_bitbuf;
                            bitsleft = outer_saved_bitsleft;
                            break;
                        }
                        bitbuf >>= total_bits;
                        bitsleft -= total_bits;

                        if entry & HUFFDEC_LITERAL != 0 {
                            *out_next = (entry >> 16) as u8;
                            out_next = out_next.add(1);
                        } else {
                            let mut length = (entry >> 16) as usize;
                            let len = (entry >> 8) & 0xFF;
                            let extra_bits = total_bits - len;
                            if extra_bits > 0 {
                                length += _bzhi_u64(saved_bitbuf >> len, extra_bits) as usize;
                            }

                            if bitsleft < 32 {
                                let word = u64::from_le((in_next as *const u64).read_unaligned());
                                bitbuf |= word << bitsleft;
                                in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                                bitsleft |= 56;
                            }

                            let offset_idx = _bzhi_u64(bitbuf, OFFSET_TABLEBITS as u32) as usize;
                            let mut entry = *d.offset_decode_table.get_unchecked(offset_idx);

                            if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                if entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                                    let main_bits = entry & 0xFF;
                                    bitbuf >>= main_bits;
                                    bitsleft -= main_bits;
                                    let subtable_idx = (entry >> 16) as usize;
                                    let subtable_bits = (entry >> 8) & 0x3F;
                                    let sub_idx = _bzhi_u64(bitbuf, subtable_bits) as usize;
                                    entry =
                                        *d.offset_decode_table.get_unchecked(subtable_idx + sub_idx);
                                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                                        in_idx = in_next.offset_from(in_ptr_start) as usize;
                                        out_idx = out_next.offset_from(out_ptr_start) as usize;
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

                            let mut offset = (entry >> 16) as usize;
                            let len = (entry >> 8) & 0xFF;
                            let extra_bits = total_bits - len;
                            if extra_bits > 0 {
                                offset += _bzhi_u64(saved_bitbuf >> len, extra_bits) as usize;
                            }

                            let current_out_idx = out_next.offset_from(out_ptr_start) as usize;
                            if offset > current_out_idx {
                                in_idx = in_next.offset_from(in_ptr_start) as usize;
                                return (DecompressResult::BadData, in_idx, current_out_idx);
                            }

                            let src = out_next.sub(offset);
                            copy_match_bmi2(out_next, src, offset, length);
                            out_next = out_next.add(length);
                        }
                    }
                    in_idx = in_next.offset_from(in_ptr_start) as usize;
                    out_idx = out_next.offset_from(out_ptr_start) as usize;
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
