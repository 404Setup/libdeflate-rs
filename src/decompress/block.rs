use super::tables::*;
use super::{DecompressResult, Decompressor, DecompressorState, refill_bits};
use std::cmp::min;

/// Copies a match of `length` bytes from `out_next - offset` to `out_next`.
///
/// # Safety
///
/// `out_next - offset .. out_next` must be initialized and `out_next .. out_next + length`
/// must be valid for writes.
#[inline(always)]
pub(super) unsafe fn copy_match_scalar(out_next: *mut u8, offset: usize, length: usize) {
    unsafe {
        let src = out_next.sub(offset);
        if offset >= length {
            std::ptr::copy_nonoverlapping(src, out_next, length);
        } else if offset == 1 {
            std::ptr::write_bytes(out_next, *src, length);
        } else if offset < 8 {
            let pattern = prepare_pattern(offset, src);
            let mut i = 0;
            if offset == 2 || offset == 4 {
                while i + 32 <= length {
                    std::ptr::write_unaligned(out_next.add(i) as *mut u64, pattern);
                    std::ptr::write_unaligned(out_next.add(i + 8) as *mut u64, pattern);
                    std::ptr::write_unaligned(out_next.add(i + 16) as *mut u64, pattern);
                    std::ptr::write_unaligned(out_next.add(i + 24) as *mut u64, pattern);
                    i += 32;
                }
                while i + 8 <= length {
                    std::ptr::write_unaligned(out_next.add(i) as *mut u64, pattern);
                    i += 8;
                }
                let pat_bytes = pattern.to_ne_bytes();
                while i < length {
                    *out_next.add(i) = pat_bytes[i & 7];
                    i += 1;
                }
            } else {
                while i + 8 <= length {
                    std::ptr::write_unaligned(out_next.add(i) as *mut u64, pattern);
                    i += offset;
                }
                while i < length {
                    *out_next.add(i) = *src.add(i);
                    i += 1;
                }
            }
        } else {
            let mut copied = 0;
            while copied < length {
                let copy_len = min(offset, length - copied);
                std::ptr::copy_nonoverlapping(src.add(copied), out_next.add(copied), copy_len);
                copied += copy_len;
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn prepare_pattern(offset: usize, src_ptr: *const u8) -> u64 {
    unsafe {
        match offset {
            1 => {
                let b = *src_ptr as u64;
                b.wrapping_mul(0x0101010101010101)
            }
            2 => {
                let w = std::ptr::read_unaligned(src_ptr as *const u16) as u64;
                w | (w << 16) | (w << 32) | (w << 48)
            }
            3 => {
                let w = (src_ptr as *const u16).read_unaligned().to_le() as u64;
                let b = *src_ptr.add(2) as u64;
                let p = w | (b << 16);
                let p_le = p | (p << 24) | (p << 48);
                u64::from_le(p_le)
            }
            4 => {
                let w = std::ptr::read_unaligned(src_ptr as *const u32) as u64;
                w | (w << 32)
            }
            5 => {
                let d = (src_ptr as *const u32).read_unaligned().to_le() as u64;
                let b = *src_ptr.add(4) as u64;
                let p = d | (b << 32);
                let p_le = p | (p << 40);
                u64::from_le(p_le)
            }
            6 => {
                let d = (src_ptr as *const u32).read_unaligned().to_le() as u64;
                let w = (src_ptr.add(4) as *const u16).read_unaligned().to_le() as u64;
                let p = d | (w << 32);
                let p_le = p | (p << 48);
                u64::from_le(p_le)
            }
            7 => {
                let d = (src_ptr as *const u32).read_unaligned().to_le() as u64;
                let w = (src_ptr.add(4) as *const u16).read_unaligned().to_le() as u64;
                let b = *src_ptr.add(6) as u64;
                let p = d | (w << 32) | (b << 48);
                let p_le = p | (p << 56);
                u64::from_le(p_le)
            }
            _ => {
                let mut p_le = 0u64;
                for i in 0..offset {
                    p_le |= (*src_ptr.add(i) as u64) << (i * 8);
                }
                for i in 0..(8 - offset) {
                    p_le |= (*src_ptr.add(i) as u64) << ((offset + i) * 8);
                }
                u64::from_le(p_le)
            }
        }
    }
}

impl Decompressor {
    #[inline(always)]
    fn decode_offset_checked(
        &mut self,
        input: &[u8],
        in_idx: &mut usize,
        checkpoint: (usize, u64, u32),
    ) -> Result<usize, DecompressResult> {
        refill_bits!(input, *in_idx, self.bitbuf, self.bitsleft);
        let mut entry =
            self.offset_decode_table[(self.bitbuf as usize) & ((1 << OFFSET_TABLEBITS) - 1)];
        if entry & HUFFDEC_EXCEPTIONAL != 0 {
            if entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                let main_bits = entry & 0xFF;
                if self.bitsleft < main_bits {
                    (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                    return Err(DecompressResult::ShortInput);
                }
                self.bitbuf >>= main_bits;
                self.bitsleft -= main_bits;
                let subtable_idx = (entry >> 16) as usize;
                let subtable_bits = (entry >> 8) & 0x3F;
                entry = self.offset_decode_table
                    [subtable_idx + ((self.bitbuf as usize) & ((1 << subtable_bits) - 1))];
                if entry & HUFFDEC_EXCEPTIONAL != 0 {
                    let needed = entry & 0xFF;
                    if self.bitsleft < needed {
                        (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                        return Err(DecompressResult::ShortInput);
                    }
                    return Err(DecompressResult::BadData);
                }
            } else {
                let needed = entry & 0xFF;
                if self.bitsleft < needed {
                    (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                    return Err(DecompressResult::ShortInput);
                }
                return Err(DecompressResult::BadData);
            }
        }
        let saved_bitbuf = self.bitbuf;
        let total_bits = entry & 0xFF;
        if self.bitsleft < total_bits {
            (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
            return Err(DecompressResult::ShortInput);
        }
        self.bitbuf >>= total_bits;
        self.bitsleft -= total_bits;
        let mut offset = (entry >> 16) as usize;
        let len = (entry >> 8) & 0xFF;
        let extra_bits = total_bits - len;
        if extra_bits > 0 {
            offset += ((saved_bitbuf >> len) as usize) & ((1 << extra_bits) - 1);
        }
        Ok(offset)
    }

    pub(crate) unsafe fn decompress_huffman_block_ptr(
        &mut self,
        input: &[u8],
        in_idx: &mut usize,
        out_ptr_start: *mut u8,
        out_len: usize,
        out_idx: &mut usize,
    ) -> DecompressResult {
        let litlen_tablemask = (1 << self.litlen_tablebits) - 1;

        if let DecompressorState::BlockBodyOffset {
            length,
            extra_bits: _,
        } = self.state
        {
            let checkpoint = (*in_idx, self.bitbuf, self.bitsleft);
            let offset = match self.decode_offset_checked(input, in_idx, checkpoint) {
                Ok(off) => off,
                Err(res) => return res,
            };
            if offset > *out_idx {
                return DecompressResult::BadData;
            }
            if length > out_len - *out_idx {
                (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                return DecompressResult::InsufficientSpace;
            }
            unsafe {
                copy_match_scalar(out_ptr_start.add(*out_idx), offset, length);
            }
            *out_idx += length;
            self.state = DecompressorState::BlockBody;
        }

        let in_ptr_start = input.as_ptr();
        let in_ptr_end = unsafe { in_ptr_start.add(input.len()) };
        let out_ptr_end = unsafe { out_ptr_start.add(out_len) };

        loop {
            // Register-resident fast loop; re-entered after handling any exceptional symbol.
            let mut bitbuf = self.bitbuf;
            let mut bitsleft = self.bitsleft;
            let mut in_next = unsafe { in_ptr_start.add(*in_idx) };
            let mut out_next = unsafe { out_ptr_start.add(*out_idx) };

            unsafe {
                while in_ptr_end.offset_from(in_next) >= 15
                    && out_ptr_end.offset_from(out_next) >= 258
                {
                    if bitsleft < 32 {
                        let word = u64::from_le((in_next as *const u64).read_unaligned());
                        bitbuf |= word << bitsleft;
                        in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                        bitsleft |= 56;
                    }

                    let entry = *self
                        .litlen_decode_table
                        .get_unchecked((bitbuf as usize) & litlen_tablemask);

                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                        break;
                    }

                    if entry & HUFFDEC_LITERAL != 0 {
                        let total_bits = entry & 0xFF;
                        bitbuf >>= total_bits;
                        bitsleft -= total_bits;
                        *out_next = (entry >> 16) as u8;
                        out_next = out_next.add(1);
                    } else {
                        let len = (entry >> 8) & 0xFF;
                        bitbuf >>= len;
                        bitsleft -= len;

                        let mut length = (entry >> 16) as usize;
                        let total_bits = entry & 0xFF;
                        let extra_bits = total_bits - len;

                        if extra_bits > 0 {
                            length += (bitbuf as usize) & ((1 << extra_bits) - 1);
                            bitbuf >>= extra_bits;
                            bitsleft -= extra_bits;
                        }

                        if bitsleft < 32 {
                            let word = u64::from_le((in_next as *const u64).read_unaligned());
                            bitbuf |= word << bitsleft;
                            in_next = in_next.add(((63 - bitsleft) >> 3) as usize);
                            bitsleft |= 56;
                        }

                        let mut off_entry = *self
                            .offset_decode_table
                            .get_unchecked((bitbuf as usize) & ((1 << OFFSET_TABLEBITS) - 1));

                        if off_entry & HUFFDEC_EXCEPTIONAL != 0 {
                            if off_entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                                let main_bits = off_entry & 0xFF;
                                bitbuf >>= main_bits;
                                bitsleft -= main_bits;
                                let subtable_idx = (off_entry >> 16) as usize;
                                let subtable_bits = (off_entry >> 8) & 0x3F;
                                off_entry = *self.offset_decode_table.get_unchecked(
                                    subtable_idx + ((bitbuf as usize) & ((1 << subtable_bits) - 1)),
                                );
                                if off_entry & HUFFDEC_EXCEPTIONAL != 0 {
                                    self.bitbuf = bitbuf;
                                    self.bitsleft = bitsleft;
                                    *in_idx = in_next.offset_from(in_ptr_start) as usize;
                                    *out_idx = out_next.offset_from(out_ptr_start) as usize;
                                    return DecompressResult::BadData;
                                }
                            } else {
                                self.bitbuf = bitbuf;
                                self.bitsleft = bitsleft;
                                *in_idx = in_next.offset_from(in_ptr_start) as usize;
                                *out_idx = out_next.offset_from(out_ptr_start) as usize;
                                return DecompressResult::BadData;
                            }
                        }

                        let len_off = (off_entry >> 8) & 0xFF;
                        bitbuf >>= len_off;
                        bitsleft -= len_off;

                        let mut offset = (off_entry >> 16) as usize;
                        let total_bits_off = off_entry & 0xFF;
                        let extra_bits_off = total_bits_off - len_off;

                        if extra_bits_off > 0 {
                            offset += (bitbuf as usize) & ((1 << extra_bits_off) - 1);
                            bitbuf >>= extra_bits_off;
                            bitsleft -= extra_bits_off;
                        }

                        let current_out_idx = out_next.offset_from(out_ptr_start) as usize;
                        if offset > current_out_idx {
                            self.bitbuf = bitbuf;
                            self.bitsleft = bitsleft;
                            *in_idx = in_next.offset_from(in_ptr_start) as usize;
                            *out_idx = current_out_idx;
                            return DecompressResult::BadData;
                        }

                        copy_match_scalar(out_next, offset, length);
                        out_next = out_next.add(length);
                    }
                }
            }

            self.bitbuf = bitbuf;
            self.bitsleft = bitsleft;
            *in_idx = unsafe { in_next.offset_from(in_ptr_start) as usize };
            *out_idx = unsafe { out_next.offset_from(out_ptr_start) as usize };

            // Retry the entire symbol when either input or output is incomplete.
            let checkpoint = (*in_idx, self.bitbuf, self.bitsleft);
            refill_bits!(input, *in_idx, self.bitbuf, self.bitsleft);
            let mut entry = self.litlen_decode_table[(self.bitbuf as usize) & litlen_tablemask];
            if entry & HUFFDEC_EXCEPTIONAL != 0 {
                if entry & HUFFDEC_END_OF_BLOCK != 0 {
                    let eob_bits = entry & 0xFF;
                    if self.bitsleft < eob_bits {
                        (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                        return DecompressResult::ShortInput;
                    }
                    self.bitbuf >>= eob_bits;
                    self.bitsleft -= eob_bits;
                    return DecompressResult::Success;
                }
                if entry & HUFFDEC_SUBTABLE_POINTER != 0 {
                    let main_bits = entry & 0xFF;
                    if self.bitsleft < main_bits {
                        (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                        return DecompressResult::ShortInput;
                    }
                    self.bitbuf >>= main_bits;
                    self.bitsleft -= main_bits;
                    let subtable_idx = (entry >> 16) as usize;
                    let subtable_bits = (entry >> 8) & 0x3F;
                    entry = self.litlen_decode_table
                        [subtable_idx + ((self.bitbuf as usize) & ((1 << subtable_bits) - 1))];
                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                        if entry & HUFFDEC_END_OF_BLOCK != 0 {
                            let eob_bits = entry & 0xFF;
                            if self.bitsleft < eob_bits {
                                (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                                return DecompressResult::ShortInput;
                            }
                            self.bitbuf >>= eob_bits;
                            self.bitsleft -= eob_bits;
                            return DecompressResult::Success;
                        }
                        let needed = entry & 0xFF;
                        if self.bitsleft < needed {
                            (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                            return DecompressResult::ShortInput;
                        }
                        return DecompressResult::BadData;
                    }
                } else {
                    let needed = entry & 0xFF;
                    if self.bitsleft < needed {
                        (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                        return DecompressResult::ShortInput;
                    }
                    return DecompressResult::BadData;
                }
            }
            let saved_bitbuf = self.bitbuf;
            let total_bits = entry & 0xFF;
            if self.bitsleft < total_bits {
                (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                return DecompressResult::ShortInput;
            }
            self.bitbuf >>= total_bits;
            self.bitsleft -= total_bits;
            if entry & HUFFDEC_LITERAL != 0 {
                if *out_idx >= out_len {
                    (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                    return DecompressResult::InsufficientSpace;
                }
                unsafe {
                    *out_ptr_start.add(*out_idx) = (entry >> 16) as u8;
                }
                *out_idx += 1;
            } else {
                let mut length = (entry >> 16) as usize;
                let len = (entry >> 8) & 0xFF;
                let extra_bits = total_bits - len;
                if extra_bits > 0 {
                    length += ((saved_bitbuf >> len) as usize) & ((1 << extra_bits) - 1);
                }
                let offset = match self.decode_offset_checked(input, in_idx, checkpoint) {
                    Ok(off) => off,
                    Err(res) => return res,
                };
                if offset > *out_idx {
                    return DecompressResult::BadData;
                }
                if length > out_len - *out_idx {
                    (*in_idx, self.bitbuf, self.bitsleft) = checkpoint;
                    return DecompressResult::InsufficientSpace;
                }
                unsafe {
                    copy_match_scalar(out_ptr_start.add(*out_idx), offset, length);
                }
                *out_idx += length;
            }
        }
    }
}
