use super::Compressor;
use super::bitstream::Bitstream;
use super::huffman_comp::make_huffman_code;
use super::tables::{MAX_PRE_CODEWORD_LEN, PRECODE_PERMUTATION};
use crate::common::*;
use std::cmp::min;

#[derive(Clone, Copy)]
pub(super) struct Sequence {
    pub(super) litrunlen: u32,
    length: u16,
    offset: u16,
}

impl Sequence {
    #[inline(always)]
    pub(super) fn new(litrunlen: u32, len: u16, offset: u16, off_slot: u8) -> Self {
        Self {
            litrunlen,
            length: len | ((off_slot as u16) << 9),
            offset,
        }
    }

    #[inline(always)]
    fn len(&self) -> u16 {
        self.length & 0x1FF
    }

    #[inline(always)]
    fn off_slot(&self) -> usize {
        (self.length >> 9) as usize
    }
}

pub(super) struct DynamicHeaderPlan {
    num_litlen_syms: usize,
    num_offset_syms: usize,
    num_precode_syms: usize,
    precode_freqs: [u32; 19],
    precode_lens: [u8; 19],
    precode_codewords: [u32; 19],
    precode_items: [u16; DEFLATE_NUM_LITLEN_SYMS + DEFLATE_NUM_OFFSET_SYMS],
    num_precode_items: usize,
}

impl DynamicHeaderPlan {
    pub(super) fn build(
        litlen_lens: &[u8; DEFLATE_NUM_LITLEN_SYMS],
        offset_lens: &[u8; DEFLATE_NUM_OFFSET_SYMS],
    ) -> Self {
        let mut num_litlen_syms = DEFLATE_NUM_LITLEN_SYMS;
        while num_litlen_syms > 257 && litlen_lens[num_litlen_syms - 1] == 0 {
            num_litlen_syms -= 1;
        }
        let mut num_offset_syms = DEFLATE_NUM_OFFSET_SYMS;
        while num_offset_syms > 1 && offset_lens[num_offset_syms - 1] == 0 {
            num_offset_syms -= 1;
        }

        let mut lens = [0u8; DEFLATE_NUM_LITLEN_SYMS + DEFLATE_NUM_OFFSET_SYMS];
        let lens_len = num_litlen_syms + num_offset_syms;
        lens[..num_litlen_syms].copy_from_slice(&litlen_lens[..num_litlen_syms]);
        lens[num_litlen_syms..lens_len].copy_from_slice(&offset_lens[..num_offset_syms]);

        let mut precode_freqs = [0u32; 19];
        let mut precode_items = [0u16; DEFLATE_NUM_LITLEN_SYMS + DEFLATE_NUM_OFFSET_SYMS];
        let mut num_precode_items = 0;

        let mut i = 0;
        while i < lens_len {
            let len = lens[i];
            let mut total_run = 1;
            while i + total_run < lens_len && lens[i + total_run] == len {
                total_run += 1;
            }
            let mut run = total_run;

            if len == 0 {
                while run >= 11 {
                    let c = min(run, 138);
                    precode_items[num_precode_items] = (18 << 8) | ((c - 11) as u16);
                    num_precode_items += 1;
                    precode_freqs[18] += 1;
                    run -= c;
                }
                if run >= 3 {
                    let c = min(run, 10);
                    precode_items[num_precode_items] = (17 << 8) | ((c - 3) as u16);
                    num_precode_items += 1;
                    precode_freqs[17] += 1;
                    run -= c;
                }
            } else if run >= 4 {
                precode_items[num_precode_items] = (len as u16) << 8;
                num_precode_items += 1;
                precode_freqs[len as usize] += 1;
                run -= 1;
                while run >= 3 {
                    let c = min(run, 6);
                    precode_items[num_precode_items] = (16 << 8) | ((c - 3) as u16);
                    num_precode_items += 1;
                    precode_freqs[16] += 1;
                    run -= c;
                }
            }
            while run > 0 {
                precode_items[num_precode_items] = (len as u16) << 8;
                num_precode_items += 1;
                precode_freqs[len as usize] += 1;
                run -= 1;
            }
            i += total_run;
        }

        let mut precode_lens = [0u8; 19];
        let mut precode_codewords = [0u32; 19];
        make_huffman_code(
            19,
            MAX_PRE_CODEWORD_LEN,
            &precode_freqs,
            &mut precode_lens,
            &mut precode_codewords,
        );

        let mut num_precode_syms = 19;
        while num_precode_syms > 4 && precode_lens[PRECODE_PERMUTATION[num_precode_syms - 1]] == 0 {
            num_precode_syms -= 1;
        }

        Self {
            num_litlen_syms,
            num_offset_syms,
            num_precode_syms,
            precode_freqs,
            precode_lens,
            precode_codewords,
            precode_items,
            num_precode_items,
        }
    }

    pub(super) fn bit_size(&self) -> usize {
        let mut bits = 5 + 5 + 4 + self.num_precode_syms * 3;
        for (sym, &freq) in self.precode_freqs.iter().enumerate() {
            if freq > 0 {
                let extra = match sym {
                    16 => 2,
                    17 => 3,
                    18 => 7,
                    _ => 0,
                };
                bits += (freq as usize) * ((self.precode_lens[sym] as usize) + extra);
            }
        }
        bits
    }
}

/// Branchless 64-bit bit flush requiring `*bitcount < 8`, `len <= 56`,
/// and at least 8 writable bytes at `out_ptr.add(*out_idx)`.
#[inline(always)]
unsafe fn flush_bits_branchless(
    out_ptr: *mut u8,
    out_idx: &mut usize,
    bitbuf: &mut u64,
    bitcount: &mut u32,
    code: u64,
    len: u32,
) {
    debug_assert!(*bitcount < 8);
    debug_assert!(len <= 56);
    let buf = *bitbuf | (code << *bitcount);
    let new_count = *bitcount + len;
    std::ptr::write_unaligned(out_ptr.add(*out_idx) as *mut u64, buf.to_le());
    *out_idx += (new_count >> 3) as usize;
    *bitbuf = buf >> (new_count & !7);
    *bitcount = new_count & 7;
}

#[inline(always)]
pub(super) fn write_stored_header(bs: &mut Bitstream, len: u16) -> bool {
    if bs.out_idx + 4 > bs.output.len() {
        return false;
    }
    let nlen = !len;
    unsafe {
        let dst = bs.output.as_mut_ptr().add(bs.out_idx) as *mut u8;
        std::ptr::copy_nonoverlapping(len.to_le_bytes().as_ptr(), dst, 2);
        std::ptr::copy_nonoverlapping(nlen.to_le_bytes().as_ptr(), dst.add(2), 2);
    }
    bs.out_idx += 4;
    true
}

impl Compressor {
    #[allow(dead_code)]
    pub(super) fn calculate_dynamic_header_size(&self) -> usize {
        DynamicHeaderPlan::build(&self.litlen_lens, &self.offset_lens).bit_size()
    }

    pub(super) fn write_dynamic_huffman_header_with_plan(
        &self,
        bs: &mut Bitstream,
        plan: &DynamicHeaderPlan,
    ) -> bool {
        if !bs.write_bits((plan.num_litlen_syms - 257) as u32, 5)
            || !bs.write_bits((plan.num_offset_syms - 1) as u32, 5)
            || !bs.write_bits((plan.num_precode_syms - 4) as u32, 4)
        {
            return false;
        }
        for &sym_idx in &PRECODE_PERMUTATION[..plan.num_precode_syms] {
            if !bs.write_bits(plan.precode_lens[sym_idx] as u32, 3) {
                return false;
            }
        }
        for &item in &plan.precode_items[..plan.num_precode_items] {
            let sym = (item >> 8) as usize;
            let extra = (item & 0xFF) as u32;
            if !bs.write_bits(plan.precode_codewords[sym], plan.precode_lens[sym] as u32) {
                return false;
            }
            let extra_bits = match sym {
                16 => 2,
                17 => 3,
                18 => 7,
                _ => 0,
            };
            if extra_bits > 0 && !bs.write_bits(extra, extra_bits) {
                return false;
            }
        }
        true
    }

    #[allow(dead_code)]
    pub(super) fn write_dynamic_huffman_header_impl(&self, bs: &mut Bitstream) -> bool {
        let plan = DynamicHeaderPlan::build(&self.litlen_lens, &self.offset_lens);
        self.write_dynamic_huffman_header_with_plan(bs, &plan)
    }

    #[inline(always)]
    fn get_literal_code(&self, lit: u8) -> (u64, u32) {
        let entry = self.litlen_table[lit as usize];
        (entry as u32 as u64, (entry >> 32) as u32)
    }

    #[inline(always)]
    fn get_literals_2_code(&self, lit1: u8, lit2: u8) -> (u64, u32) {
        let entry1 = self.litlen_table[lit1 as usize];
        let entry2 = self.litlen_table[lit2 as usize];

        let code1 = entry1 as u32;
        let len1 = (entry1 >> 32) as u32;
        let code2 = entry2 as u32;
        let len2 = (entry2 >> 32) as u32;

        ((code1 | (code2 << len1)) as u64, len1 + len2)
    }

    #[inline(always)]
    fn get_literals_4_code(&self, lit1: u8, lit2: u8, lit3: u8, lit4: u8) -> (u64, u32) {
        let entry1 = self.litlen_table[lit1 as usize];
        let entry2 = self.litlen_table[lit2 as usize];
        let entry3 = self.litlen_table[lit3 as usize];
        let entry4 = self.litlen_table[lit4 as usize];

        let code1 = entry1 as u32 as u64;
        let len1 = (entry1 >> 32) as u32;
        let code2 = entry2 as u32 as u64;
        let len2 = (entry2 >> 32) as u32;
        let code3 = entry3 as u32 as u64;
        let len3 = (entry3 >> 32) as u32;
        let code4 = entry4 as u32 as u64;
        let len4 = (entry4 >> 32) as u32;

        let len12 = len1 + len2;
        let len123 = len12 + len3;

        let combined_code = code1 | (code2 << len1) | (code3 << len12) | (code4 << len123);
        (combined_code, len123 + len4)
    }

    pub(super) fn write_sequences_to_bitstream(
        &self,
        bs: &mut Bitstream,
        input: &[u8],
        start_pos: usize,
    ) -> bool {
        let mut in_pos = start_pos;
        let mut bitbuf = bs.bitbuf;
        let mut bitcount = bs.bitcount;
        let mut out_idx = bs.out_idx;
        let out_ptr = bs.output.as_mut_ptr() as *mut u8;
        let out_len = bs.output.len();
        let in_ptr = input.as_ptr();

        // Drain whole bytes once so fast-path writes always start with bitcount < 8.
        while bitcount >= 8 && out_idx < out_len {
            unsafe {
                bs.output.get_unchecked_mut(out_idx).write(bitbuf as u8);
            }
            out_idx += 1;
            bitbuf >>= 8;
            bitcount -= 8;
        }

        for seq in &self.sequences {
            let mut lit_remain = seq.litrunlen as usize;
            if lit_remain > 0 {
                // Validate the entire literal run once so inner loops omit bounds checks.
                let _ = &input[in_pos..in_pos + lit_remain];
                let avail = out_len.saturating_sub(out_idx);
                if avail >= 16 && lit_remain <= (avail - 16) / 2 {
                    while lit_remain >= 4 {
                        unsafe {
                            let (code, len) = self.get_literals_4_code(
                                *in_ptr.add(in_pos),
                                *in_ptr.add(in_pos + 1),
                                *in_ptr.add(in_pos + 2),
                                *in_ptr.add(in_pos + 3),
                            );
                            flush_bits_branchless(
                                out_ptr,
                                &mut out_idx,
                                &mut bitbuf,
                                &mut bitcount,
                                code,
                                len,
                            );
                        }
                        in_pos += 4;
                        lit_remain -= 4;
                    }
                    while lit_remain >= 2 {
                        unsafe {
                            let (code, len) = self
                                .get_literals_2_code(*in_ptr.add(in_pos), *in_ptr.add(in_pos + 1));
                            flush_bits_branchless(
                                out_ptr,
                                &mut out_idx,
                                &mut bitbuf,
                                &mut bitcount,
                                code,
                                len,
                            );
                        }
                        in_pos += 2;
                        lit_remain -= 2;
                    }
                    if lit_remain > 0 {
                        unsafe {
                            let (code, len) = self.get_literal_code(*in_ptr.add(in_pos));
                            flush_bits_branchless(
                                out_ptr,
                                &mut out_idx,
                                &mut bitbuf,
                                &mut bitcount,
                                code,
                                len,
                            );
                        }
                        in_pos += 1;
                    }
                } else {
                    // Keep batched writes active even when the remaining output buffer is tight.
                    while lit_remain >= 4 && out_len.saturating_sub(out_idx) >= 8 {
                        unsafe {
                            let (code, len) = self.get_literals_4_code(
                                *in_ptr.add(in_pos),
                                *in_ptr.add(in_pos + 1),
                                *in_ptr.add(in_pos + 2),
                                *in_ptr.add(in_pos + 3),
                            );
                            flush_bits_branchless(
                                out_ptr,
                                &mut out_idx,
                                &mut bitbuf,
                                &mut bitcount,
                                code,
                                len,
                            );
                        }
                        in_pos += 4;
                        lit_remain -= 4;
                    }
                    while lit_remain >= 2 && out_len.saturating_sub(out_idx) >= 8 {
                        unsafe {
                            let (code, len) = self
                                .get_literals_2_code(*in_ptr.add(in_pos), *in_ptr.add(in_pos + 1));
                            flush_bits_branchless(
                                out_ptr,
                                &mut out_idx,
                                &mut bitbuf,
                                &mut bitcount,
                                code,
                                len,
                            );
                        }
                        in_pos += 2;
                        lit_remain -= 2;
                    }
                    while lit_remain > 0 && out_len.saturating_sub(out_idx) >= 8 {
                        unsafe {
                            let (code, len) = self.get_literal_code(*in_ptr.add(in_pos));
                            flush_bits_branchless(
                                out_ptr,
                                &mut out_idx,
                                &mut bitbuf,
                                &mut bitcount,
                                code,
                                len,
                            );
                        }
                        in_pos += 1;
                        lit_remain -= 1;
                    }
                    if lit_remain > 0 {
                        bs.bitbuf = bitbuf;
                        bs.bitcount = bitcount;
                        bs.out_idx = out_idx;
                        for _ in 0..lit_remain {
                            if !self.write_literal(bs, unsafe { *in_ptr.add(in_pos) }) {
                                return false;
                            }
                            in_pos += 1;
                        }
                        bitbuf = bs.bitbuf;
                        bitcount = bs.bitcount;
                        out_idx = bs.out_idx;
                    }
                }
            }

            let len = seq.len();
            if len >= 3 {
                let offset = seq.offset as usize;
                let off_slot = seq.off_slot();
                if out_len.saturating_sub(out_idx) >= 8 {
                    unsafe {
                        let entry = self.match_len_table[len as usize];
                        let len_val = entry as u32;
                        let len_len = (entry >> 32) as u32;

                        let entry_off = self.offset_table[off_slot];
                        let off_code = entry_off as u32;
                        let off_len = (entry_off >> 32) as u8 as u32;
                        let extra_bits = (entry_off >> 40) as u8 as u32;
                        let base = (entry_off >> 48) as u16 as u32;

                        let off_val = off_code | ((offset as u32).wrapping_sub(base) << off_len);
                        let off_len_total = off_len + extra_bits;

                        // Max combined length is (14 + 5) + (15 + 13) = 47 <= 56 bits.
                        let combined_code = (len_val as u64) | ((off_val as u64) << len_len);
                        let combined_len = len_len + off_len_total;
                        flush_bits_branchless(
                            out_ptr,
                            &mut out_idx,
                            &mut bitbuf,
                            &mut bitcount,
                            combined_code,
                            combined_len,
                        );
                    }
                } else {
                    bs.bitbuf = bitbuf;
                    bs.bitcount = bitcount;
                    bs.out_idx = out_idx;
                    if !self.write_match(bs, len as usize, offset, off_slot) {
                        return false;
                    }
                    bitbuf = bs.bitbuf;
                    bitcount = bs.bitcount;
                    out_idx = bs.out_idx;
                }
                in_pos += len as usize;
            }
        }

        bs.bitbuf = bitbuf;
        bs.bitcount = bitcount;
        bs.out_idx = out_idx;
        true
    }

    fn write_literal(&self, bs: &mut Bitstream, lit: u8) -> bool {
        let entry = self.litlen_table[lit as usize];
        unsafe { bs.write_bits_unchecked(entry as u32, (entry >> 32) as u32) }
    }

    pub(super) fn write_sym(&self, bs: &mut Bitstream, sym: usize) -> bool {
        let entry = self.litlen_table[sym];
        unsafe { bs.write_bits_unchecked(entry as u32, (entry >> 32) as u32) }
    }

    fn write_match(&self, bs: &mut Bitstream, len: usize, offset: usize, off_slot: usize) -> bool {
        let entry = self.match_len_table[len];
        let len_val = entry as u32;
        let len_len = (entry >> 32) as u32;

        if !unsafe { bs.write_bits_upto_32(len_val, len_len) } {
            return false;
        }

        let entry = self.offset_table[off_slot];
        let off_code = entry as u32;
        let off_len = (entry >> 32) as u8 as u32;
        let extra_bits = (entry >> 40) as u8 as u32;
        let base = (entry >> 48) as u16 as u32;

        let off_val = off_code | ((offset as u32).wrapping_sub(base) << off_len);
        let off_len_total = off_len + extra_bits;

        unsafe { bs.write_bits_upto_32(off_val, off_len_total) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::{CompressResult, FlushMode};
    use crate::decompress::{DecompressResult, Decompressor};
    use std::mem::MaybeUninit;

    #[test]
    fn test_dynamic_header_size_matches_written_bits() {
        let mut comp = Compressor::new(6);
        comp.litlen_freqs[b'a' as usize] = 10;
        comp.litlen_freqs[256] = 1;
        comp.offset_freqs.fill(0);
        comp.build_dynamic_huffman_codes();

        let expected = comp.calculate_dynamic_header_size();
        let mut buf = [MaybeUninit::uninit(); 1024];
        let mut bs = Bitstream::new(&mut buf);
        assert!(comp.write_dynamic_huffman_header_impl(&mut bs));
        let written_bits = bs.out_idx * 8 + bs.bitcount as usize;
        assert_eq!(written_bits, expected);
    }

    #[test]
    fn test_write_sequences_tight_buffer() {
        let mut comp = Compressor::new(1);
        let input: Vec<u8> = (0..5000).map(|i| ((i * 31 + 17) % 251) as u8).collect();
        let bound = Compressor::deflate_compress_bound(input.len());
        let mut out = vec![MaybeUninit::uninit(); bound];
        let (res, size, _) = comp.compress(&input, &mut out, FlushMode::Finish);
        assert_eq!(res, CompressResult::Success);

        let compressed = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, size) };
        let mut decomp = Decompressor::new();
        let mut recovered = vec![MaybeUninit::uninit(); input.len()];
        let (dres, _, dsize) = unsafe { decomp.decompress_uninit(compressed, &mut recovered) };
        assert_eq!(dres, DecompressResult::Success);
        assert_eq!(dsize, input.len());
        let recovered =
            unsafe { std::slice::from_raw_parts(recovered.as_ptr() as *const u8, dsize) };
        assert_eq!(recovered, &input[..]);
    }
}
