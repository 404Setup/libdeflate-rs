use super::Compressor;
use super::bitstream::Bitstream;
use super::huffman_comp::make_huffman_code;
use super::matchfinder::MatchFinderTrait;
use super::seq_writer::{DynamicHeaderPlan, Sequence, write_stored_header};
use super::tables::{
    LENGTH_EXTRA_BITS_TABLE, MAX_LITLEN_CODEWORD_LEN, MAX_OFFSET_CODEWORD_LEN,
    OFFSET_EXTRA_BITS_TABLE, get_length_slot, get_offset_slot, uncompressed_block_cost_at,
};
use crate::common::*;
use std::cmp::min;

const DP_INF_COST: u32 = 0x3FFF_FFFF;

impl Compressor {
    pub(super) fn calculate_block_size_fast<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        in_idx: usize,
        cur_bits: usize,
    ) -> (usize, usize) {
        let (processed, static_bits) = self.scan_level1_block(mf, input, in_idx, false);
        let bits = static_bits.min(uncompressed_block_cost_at(processed, cur_bits));
        (processed, bits)
    }

    pub(super) fn calculate_block_size_greedy_lazy<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        in_idx: usize,
        cur_bits: usize,
    ) -> (usize, usize) {
        let lazy_depth = if self.compression_level >= 8 {
            2
        } else if self.compression_level >= 5 {
            1
        } else {
            0
        };
        let processed = self.decide_greedy_sequences(mf, input, in_idx, lazy_depth);
        self.build_dynamic_huffman_codes();

        let extra_bits = self.calculate_extra_bits();
        let dynamic_cost = 3
            + DynamicHeaderPlan::build(&self.litlen_lens, &self.offset_lens).bit_size()
            + self.calculate_huffman_bits()
            + extra_bits;
        let static_cost = 3 + self.calculate_static_huffman_bits() + extra_bits;
        let bits = dynamic_cost
            .min(static_cost)
            .min(uncompressed_block_cost_at(processed, cur_bits));
        (processed, bits)
    }

    pub(super) fn calculate_block_size_near_optimal<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        in_idx: usize,
        cur_bits: usize,
    ) -> (usize, usize) {
        let processed = self.run_near_optimal_dp(mf, input, in_idx);
        let extra_bits = self.calculate_extra_bits();
        let dynamic_cost = 3
            + DynamicHeaderPlan::build(&self.litlen_lens, &self.offset_lens).bit_size()
            + self.calculate_huffman_bits()
            + extra_bits;
        let static_cost = 3 + self.calculate_static_huffman_bits() + extra_bits;
        let bits = dynamic_cost
            .min(static_cost)
            .min(uncompressed_block_cost_at(processed, cur_bits));
        (processed, bits)
    }

    pub(super) fn build_dynamic_huffman_codes(&mut self) {
        make_huffman_code(
            DEFLATE_NUM_LITLEN_SYMS,
            MAX_LITLEN_CODEWORD_LEN,
            &self.litlen_freqs,
            &mut self.litlen_lens,
            &mut self.litlen_codewords,
        );
        make_huffman_code(
            DEFLATE_NUM_OFFSET_SYMS,
            MAX_OFFSET_CODEWORD_LEN,
            &self.offset_freqs,
            &mut self.offset_lens,
            &mut self.offset_codewords,
        );
    }

    fn run_dp_pass(&mut self, block_input: &[u8], processed: usize) {
        self.dp_costs.clear();
        self.dp_costs.resize(processed + 1, DP_INF_COST);
        self.dp_costs[0] = 0;

        self.dp_path.clear();
        self.dp_path.resize(processed + 1, 0);

        for pos in 0..processed {
            let cur_cost = self.dp_costs[pos];
            if cur_cost >= DP_INF_COST {
                continue;
            }

            let lit_cost = self.literal_costs[block_input[pos] as usize];
            if cur_cost + lit_cost < self.dp_costs[pos + 1] {
                self.dp_costs[pos + 1] = cur_cost + lit_cost;
                self.dp_path[pos + 1] = 1_u32;
            }

            let m_start = self.match_offsets[pos] as usize;
            let m_end = self.match_offsets[pos + 1] as usize;
            let max_rem = processed - pos;
            let mut prev_len = 2usize;
            for &packed in &self.match_cache[m_start..m_end] {
                let len = (packed & 0xFFFF) as usize;
                let sub_max = len.min(max_rem);
                if sub_max > prev_len {
                    let off_bits = packed & 0xFFFF_0000;
                    let offset = (packed >> 16) as usize;
                    let off_cost = unsafe {
                        *self
                            .offset_slot_costs
                            .get_unchecked(get_offset_slot(offset))
                    };
                    let base_cost = cur_cost + off_cost;
                    let full_range = self.compression_level >= 12 || sub_max - prev_len <= 16;
                    if full_range {
                        for sub_len in (prev_len + 1)..=sub_max {
                            let cost =
                                unsafe { base_cost + *self.length_costs.get_unchecked(sub_len) };
                            let dst = pos + sub_len;
                            unsafe {
                                let dp_cost = self.dp_costs.get_unchecked_mut(dst);
                                if cost < *dp_cost {
                                    *dp_cost = cost;
                                    *self.dp_path.get_unchecked_mut(dst) =
                                        (sub_len as u32) | off_bits;
                                }
                            }
                        }
                    } else {
                        let head_end = (prev_len + 4).min(sub_max);
                        let tail_start = (sub_max - 4).max(head_end + 1);
                        for sub_len in ((prev_len + 1)..=head_end).chain(tail_start..=sub_max) {
                            let cost =
                                unsafe { base_cost + *self.length_costs.get_unchecked(sub_len) };
                            let dst = pos + sub_len;
                            unsafe {
                                let dp_cost = self.dp_costs.get_unchecked_mut(dst);
                                if cost < *dp_cost {
                                    *dp_cost = cost;
                                    *self.dp_path.get_unchecked_mut(dst) =
                                        (sub_len as u32) | off_bits;
                                }
                            }
                        }
                    }
                    prev_len = sub_max;
                }
                if len >= max_rem {
                    break;
                }
            }
        }

        self.sequences.clear();
        self.litlen_freqs.fill(0);
        self.offset_freqs.fill(0);
        self.litlen_freqs[256] = 1;

        let mut pos = processed;
        self.path_nodes.clear();
        while pos > 0 {
            let packed = self.dp_path[pos];
            let length = (packed & 0xFFFF) as u16;
            let offset = (packed >> 16) as u16;
            debug_assert!(length >= 1);
            self.path_nodes.push((length, offset));
            pos -= length as usize;
        }

        let mut litrunlen = 0;
        let mut cur_pos = 0;
        for &(length, offset) in self.path_nodes.iter().rev() {
            if length == 1 {
                self.litlen_freqs[block_input[cur_pos] as usize] += 1;
                litrunlen += 1;
                cur_pos += 1;
            } else {
                let off_slot = get_offset_slot(offset as usize);
                self.sequences
                    .push(Sequence::new(litrunlen, length, offset, off_slot as u8));
                self.litlen_freqs[257 + get_length_slot(length as usize)] += 1;
                self.offset_freqs[off_slot] += 1;
                litrunlen = 0;
                cur_pos += length as usize;
            }
        }
        self.sequences.push(Sequence::new(litrunlen, 0, 0, 0));
    }

    fn run_near_optimal_dp<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        start_pos: usize,
    ) -> usize {
        // Collect all BT matches and pass-1 greedy frequencies in a single pass so
        // we neither traverse the binary tree twice nor wipe cross-block window history.
        self.split_stats.reset();
        self.litlen_freqs.fill(0);
        self.offset_freqs.fill(0);
        self.match_cache.clear();
        self.match_offsets.clear();
        self.match_offsets.push(0);

        let mut in_idx = start_pos;
        let mut skip_until = start_pos;
        while in_idx < input.len() {
            let block_len = in_idx - start_pos;
            if in_idx >= skip_until
                && self
                    .split_stats
                    .should_end_block(block_len, input.len() - in_idx)
            {
                break;
            }

            let (best_len, best_offset) = mf.find_matches(
                input,
                in_idx,
                self.max_search_depth,
                self.nice_match_length,
                &mut self.matches,
            );
            for &(len, offset) in &self.matches {
                self.match_cache
                    .push((len as u32) | ((offset as u32) << 16));
            }
            self.match_offsets.push(self.match_cache.len() as u32);

            if in_idx >= skip_until {
                if best_len >= 3 {
                    let off_slot = get_offset_slot(best_offset);
                    self.split_stats.observe_match_with_slot(best_len, off_slot);
                    self.litlen_freqs[257 + get_length_slot(best_len)] += 1;
                    self.offset_freqs[off_slot] += 1;
                    skip_until = in_idx + best_len;
                } else {
                    let lit = input[in_idx];
                    self.split_stats.observe_literal(lit);
                    self.litlen_freqs[lit as usize] += 1;
                }
            }
            in_idx += 1;
        }
        self.litlen_freqs[256] += 1;

        let processed = in_idx - start_pos;
        let block_input = &input[start_pos..start_pos + processed];

        let num_dp_passes = if self.compression_level >= 11 { 2 } else { 1 };
        for _ in 0..num_dp_passes {
            self.build_dynamic_huffman_codes();
            self.update_costs();
            self.run_dp_pass(block_input, processed);
        }

        self.build_dynamic_huffman_codes();
        processed
    }

    fn calculate_huffman_bits(&self) -> usize {
        let mut bits = 0;

        bits += self
            .litlen_freqs
            .iter()
            .zip(self.litlen_lens.iter())
            .map(|(&freq, &len)| (freq as usize) * (len as usize))
            .sum::<usize>();

        bits += self
            .offset_freqs
            .iter()
            .zip(self.offset_lens.iter())
            .map(|(&freq, &len)| (freq as usize) * (len as usize))
            .sum::<usize>();

        bits
    }

    fn calculate_static_huffman_bits(&self) -> usize {
        let mut bits = 0;
        bits += self.litlen_freqs[0..144]
            .iter()
            .map(|&f| f as usize * 8)
            .sum::<usize>();
        bits += self.litlen_freqs[144..256]
            .iter()
            .map(|&f| f as usize * 9)
            .sum::<usize>();
        bits += self.litlen_freqs[256..280]
            .iter()
            .map(|&f| f as usize * 7)
            .sum::<usize>();
        bits += self.litlen_freqs[280..288]
            .iter()
            .map(|&f| f as usize * 8)
            .sum::<usize>();
        bits += self.offset_freqs[0..30]
            .iter()
            .map(|&f| f as usize * 5)
            .sum::<usize>();
        bits
    }

    fn calculate_extra_bits(&self) -> usize {
        let mut bits = self.litlen_freqs[257..286]
            .iter()
            .zip(LENGTH_EXTRA_BITS_TABLE.iter())
            .map(|(&freq, &extra)| (freq as usize) * (extra as usize))
            .sum::<usize>();

        bits += self.offset_freqs[0..30]
            .iter()
            .zip(OFFSET_EXTRA_BITS_TABLE.iter())
            .map(|(&freq, &extra)| (freq as usize) * (extra as usize))
            .sum::<usize>();

        bits
    }

    fn decide_greedy_sequences<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        start_pos: usize,
        lazy_depth: u32,
    ) -> usize {
        self.sequences.clear();
        self.split_stats.reset();
        let mut litrunlen = 0;
        let mut in_idx = start_pos;
        self.litlen_freqs.fill(0);
        self.offset_freqs.fill(0);

        while in_idx < input.len() {
            let block_len = in_idx - start_pos;
            if self
                .split_stats
                .should_end_block(block_len, input.len() - in_idx)
            {
                break;
            }

            let (mut len, mut offset) =
                mf.find_match(input, in_idx, self.max_search_depth, self.nice_match_length);

            if len >= 3 {
                let mut skipped = 0;

                if lazy_depth >= 1 && in_idx + 1 < input.len() && len < self.nice_match_length {
                    let (next_len, next_offset) = mf.find_match(
                        input,
                        in_idx + 1,
                        self.max_search_depth,
                        self.nice_match_length,
                    );
                    if next_len > len {
                        if lazy_depth >= 2
                            && in_idx + 2 < input.len()
                            && next_len < self.nice_match_length
                        {
                            let (next2_len, next2_offset) = mf.find_match(
                                input,
                                in_idx + 2,
                                self.max_search_depth,
                                self.nice_match_length,
                            );
                            if next2_len > next_len {
                                let l0 = input[in_idx];
                                let l1 = input[in_idx + 1];
                                self.split_stats.observe_literal(l0);
                                self.litlen_freqs[l0 as usize] += 1;
                                self.split_stats.observe_literal(l1);
                                self.litlen_freqs[l1 as usize] += 1;
                                litrunlen += 2;
                                in_idx += 2;

                                len = next2_len;
                                offset = next2_offset;
                            } else {
                                let l0 = input[in_idx];
                                self.split_stats.observe_literal(l0);
                                self.litlen_freqs[l0 as usize] += 1;
                                litrunlen += 1;
                                in_idx += 1;

                                len = next_len;
                                offset = next_offset;
                                skipped = 1;
                            }
                        } else {
                            let l0 = input[in_idx];
                            self.split_stats.observe_literal(l0);
                            self.litlen_freqs[l0 as usize] += 1;
                            litrunlen += 1;
                            in_idx += 1;

                            len = next_len;
                            offset = next_offset;
                        }
                    } else {
                        skipped = 1;
                    }
                }

                let off_slot = get_offset_slot(offset);
                self.sequences.push(Sequence::new(
                    litrunlen,
                    len as u16,
                    offset as u16,
                    off_slot as u8,
                ));
                self.split_stats.observe_match_with_slot(len, off_slot);
                self.litlen_freqs[257 + get_length_slot(len)] += 1;
                self.offset_freqs[off_slot] += 1;
                litrunlen = 0;
                if len - 1 > skipped {
                    mf.skip_positions(
                        input,
                        in_idx + 1 + skipped,
                        len - 1 - skipped,
                        self.max_search_depth,
                        self.nice_match_length,
                    );
                }
                in_idx += len;
            } else {
                let lit = input[in_idx];
                self.split_stats.observe_literal(lit);
                self.litlen_freqs[lit as usize] += 1;
                litrunlen += 1;
                in_idx += 1;
            }
        }
        self.sequences.push(Sequence::new(litrunlen, 0, 0, 0));
        self.litlen_freqs[256] += 1;
        in_idx - start_pos
    }

    fn write_dynamic_block_with_sequences(
        &self,
        input: &[u8],
        start_pos: usize,
        bs: &mut Bitstream,
        plan: &DynamicHeaderPlan,
        is_final: bool,
    ) -> bool {
        bs.write_bits(u32::from(is_final), 1)
            && bs.write_bits(2, 2)
            && self.write_dynamic_huffman_header_with_plan(bs, plan)
            && self.write_sequences_to_bitstream(bs, input, start_pos)
            && self.write_sym(bs, 256)
    }

    fn write_static_block_with_sequences(
        &mut self,
        input: &[u8],
        start_pos: usize,
        bs: &mut Bitstream,
        is_final: bool,
    ) -> bool {
        self.load_static_huffman_codes();
        bs.write_bits(u32::from(is_final), 1)
            && bs.write_bits(1, 2)
            && self.write_sequences_to_bitstream(bs, input, start_pos)
            && self.write_sym(bs, 256)
    }

    fn write_best_block_with_sequences(
        &mut self,
        input: &[u8],
        start_pos: usize,
        processed: usize,
        bs: &mut Bitstream,
        is_final: bool,
    ) -> bool {
        let header_plan = DynamicHeaderPlan::build(&self.litlen_lens, &self.offset_lens);
        let extra_bits = self.calculate_extra_bits();
        let dynamic_cost = 3 + header_plan.bit_size() + self.calculate_huffman_bits() + extra_bits;
        let static_cost = 3 + self.calculate_static_huffman_bits() + extra_bits;
        let uncompressed_cost = uncompressed_block_cost_at(processed, bs.bitcount as usize);

        if uncompressed_cost < dynamic_cost && uncompressed_cost < static_cost {
            self.write_uncompressed_block_impl(input, start_pos, processed, bs, is_final)
        } else if static_cost < dynamic_cost {
            self.write_static_block_with_sequences(input, start_pos, bs, is_final)
        } else {
            self.update_huffman_tables();
            self.write_dynamic_block_with_sequences(input, start_pos, bs, &header_plan, is_final)
        }
    }

    fn write_uncompressed_block_impl(
        &mut self,
        input: &[u8],
        start_pos: usize,
        processed: usize,
        bs: &mut Bitstream,
        is_final: bool,
    ) -> bool {
        let mut curr_pos = start_pos;
        let mut remain = processed;
        if remain == 0 {
            if !bs.write_bits(u32::from(is_final), 1)
                || !bs.write_bits(0, 2)
                || !bs.flush_align().0
            {
                return false;
            }
            return write_stored_header(bs, 0);
        }

        while remain > 0 {
            let block_len = min(remain, 65535);
            let bfinal = u32::from(is_final && block_len == remain);

            if !bs.write_bits(bfinal, 1) || !bs.write_bits(0, 2) || !bs.flush_align().0 {
                return false;
            }
            if bs.output.len().saturating_sub(bs.out_idx) < 4 + block_len {
                return false;
            }
            write_stored_header(bs, block_len as u16);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr().add(curr_pos),
                    bs.output.as_mut_ptr().add(bs.out_idx) as *mut u8,
                    block_len,
                );
            }
            bs.out_idx += block_len;
            curr_pos += block_len;
            remain -= block_len;
        }
        true
    }

    pub(super) fn compress_uncompressed(
        &mut self,
        input: &[u8],
        output: &mut [std::mem::MaybeUninit<u8>],
        flush_mode: super::FlushMode,
    ) -> (super::CompressResult, usize, u32) {
        let mut bs = Bitstream::new(output);
        let mut in_idx = 0;
        if input.is_empty() && flush_mode == super::FlushMode::Finish {
            if !self.write_uncompressed_block_impl(input, 0, 0, &mut bs, true) {
                return (super::CompressResult::InsufficientSpace, 0, 0);
            }
            return (super::CompressResult::Success, bs.out_idx, 0);
        }
        while in_idx < input.len() {
            let block_len = min(65535, input.len() - in_idx);
            let bfinal = in_idx + block_len >= input.len() && flush_mode == super::FlushMode::Finish;
            if !self.write_uncompressed_block_impl(input, in_idx, block_len, &mut bs, bfinal) {
                return (super::CompressResult::InsufficientSpace, 0, 0);
            }
            in_idx += block_len;
        }
        if flush_mode == super::FlushMode::Sync {
            if bs.output.len().saturating_sub(bs.out_idx) < 5 {
                return (super::CompressResult::InsufficientSpace, 0, 0);
            }
            bs.output[bs.out_idx].write(0);
            bs.output[bs.out_idx + 1].write(0);
            bs.output[bs.out_idx + 2].write(0);
            bs.output[bs.out_idx + 3].write(0xFF);
            bs.output[bs.out_idx + 4].write(0xFF);
            bs.out_idx += 5;
        }

        (super::CompressResult::Success, bs.out_idx, 0)
    }

    fn scan_level1_block<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        start_pos: usize,
        record_sequences: bool,
    ) -> (usize, usize) {
        if record_sequences {
            self.sequences.clear();
        }
        let mut litrunlen = 0;
        let mut in_idx = start_pos;
        let mut static_bits = 3 + 7; // header + EOF
        let mut misses: usize = 0;
        self.split_stats.reset();

        if input.len() <= 65536 {
            while in_idx < input.len() {
                let (len, offset) =
                    mf.find_match(input, in_idx, self.max_search_depth, self.nice_match_length);
                if len >= 3 {
                    misses = 0;
                    let off_slot = get_offset_slot(offset);
                    let len_slot = get_length_slot(len);
                    static_bits += if len_slot < 23 { 7 } else { 8 }
                        + LENGTH_EXTRA_BITS_TABLE[len_slot] as usize
                        + 5
                        + OFFSET_EXTRA_BITS_TABLE[off_slot] as usize;
                    if record_sequences {
                        self.sequences.push(Sequence::new(
                            litrunlen,
                            len as u16,
                            offset as u16,
                            off_slot as u8,
                        ));
                    }
                    litrunlen = 0;
                    mf.skip_positions(
                        input,
                        in_idx + 1,
                        len - 1,
                        self.max_search_depth,
                        self.nice_match_length,
                    );
                    in_idx += len;
                } else {
                    let step = (1 + (misses >> 6)).min(16).min(input.len() - in_idx);
                    misses += step;
                    for &lit in &input[in_idx..in_idx + step] {
                        static_bits += if lit <= 143 { 8 } else { 9 };
                    }
                    litrunlen += step as u32;
                    in_idx += step;
                }
            }
        } else {
            while in_idx < input.len() {
                let block_len = in_idx - start_pos;
                if self
                    .split_stats
                    .should_end_block(block_len, input.len() - in_idx)
                {
                    break;
                }
                let (len, offset) =
                    mf.find_match(input, in_idx, self.max_search_depth, self.nice_match_length);
                if len >= 3 {
                    misses = 0;
                    let off_slot = get_offset_slot(offset);
                    let len_slot = get_length_slot(len);
                    static_bits += if len_slot < 23 { 7 } else { 8 }
                        + LENGTH_EXTRA_BITS_TABLE[len_slot] as usize
                        + 5
                        + OFFSET_EXTRA_BITS_TABLE[off_slot] as usize;
                    self.split_stats.observe_match_with_slot(len, off_slot);
                    if record_sequences {
                        self.sequences.push(Sequence::new(
                            litrunlen,
                            len as u16,
                            offset as u16,
                            off_slot as u8,
                        ));
                    }
                    litrunlen = 0;
                    mf.skip_positions(
                        input,
                        in_idx + 1,
                        len - 1,
                        self.max_search_depth,
                        self.nice_match_length,
                    );
                    in_idx += len;
                } else {
                    let step = (1 + (misses >> 6)).min(16).min(input.len() - in_idx);
                    misses += step;
                    for &lit in &input[in_idx..in_idx + step] {
                        static_bits += if lit <= 143 { 8 } else { 9 };
                        self.split_stats.observe_literal(lit);
                    }
                    litrunlen += step as u32;
                    in_idx += step;
                }
            }
        }
        if record_sequences {
            self.sequences.push(Sequence::new(litrunlen, 0, 0, 0));
        }

        (in_idx - start_pos, static_bits)
    }

    pub(super) fn compress_greedy_block<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        start_pos: usize,
        bs: &mut Bitstream,
        lazy_depth: u32,
        final_block: bool,
    ) -> usize {
        if self.compression_level >= 2 {
            let processed = self.decide_greedy_sequences(mf, input, start_pos, lazy_depth);
            let is_final = (start_pos + processed >= input.len()) && final_block;
            self.build_dynamic_huffman_codes();
            if !self.write_best_block_with_sequences(input, start_pos, processed, bs, is_final) {
                return 0;
            }
            return processed;
        }

        let (processed, static_bits) = self.scan_level1_block(mf, input, start_pos, true);
        let is_final = (start_pos + processed >= input.len()) && final_block;
        let uncompressed_cost = uncompressed_block_cost_at(processed, bs.bitcount as usize);

        if static_bits > uncompressed_cost {
            if !self.write_uncompressed_block_impl(input, start_pos, processed, bs, is_final) {
                return 0;
            }
            return processed;
        }
        self.load_static_huffman_codes();
        if !bs.write_bits(u32::from(is_final), 1)
            || !bs.write_bits(1, 2)
            || !self.write_sequences_to_bitstream(bs, input, start_pos)
            || !self.write_sym(bs, 256)
        {
            return 0;
        }
        processed
    }

    pub(super) fn compress_near_optimal_block<T: MatchFinderTrait>(
        &mut self,
        mf: &mut T,
        input: &[u8],
        start_pos: usize,
        bs: &mut Bitstream,
        final_block: bool,
    ) -> usize {
        let processed = self.run_near_optimal_dp(mf, input, start_pos);
        let is_final = (start_pos + processed >= input.len()) && final_block;
        if !self.write_best_block_with_sequences(input, start_pos, processed, bs, is_final) {
            return 0;
        }
        processed
    }
}
