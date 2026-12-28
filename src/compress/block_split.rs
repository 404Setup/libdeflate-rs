use super::tables::SLOT_TO_OBS_IDX;
use crate::common::{MIN_BLOCK_LENGTH, SOFT_MAX_BLOCK_LENGTH, bsr32};

const NUM_LITERAL_OBSERVATION_TYPES: usize = 8;
const NUM_MATCH_OBSERVATION_TYPES: usize = 2;
const NUM_OFFSET_OBSERVATION_TYPES: usize = 4;
const NUM_OBSERVATION_TYPES: usize =
    NUM_LITERAL_OBSERVATION_TYPES + NUM_MATCH_OBSERVATION_TYPES + NUM_OFFSET_OBSERVATION_TYPES;
const NUM_OBSERVATIONS_PER_BLOCK_CHECK: u32 = 2048;

pub(super) struct BlockSplitStats {
    new_observations: [u32; NUM_OBSERVATION_TYPES],
    observations: [u32; NUM_OBSERVATION_TYPES],
    num_new_observations: u32,
    num_observations: u32,
}

impl BlockSplitStats {
    pub(super) fn new() -> Self {
        Self {
            new_observations: [0; NUM_OBSERVATION_TYPES],
            observations: [0; NUM_OBSERVATION_TYPES],
            num_new_observations: 0,
            num_observations: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.new_observations.fill(0);
        self.observations.fill(0);
        self.num_new_observations = 0;
        self.num_observations = 0;
    }

    #[inline(always)]
    pub(super) fn observe_literal(&mut self, lit: u8) {
        unsafe {
            *self.new_observations.get_unchecked_mut((lit >> 5) as usize) += 1;
        }
        self.num_new_observations += 1;
    }

    #[inline(always)]
    pub(super) fn observe_match_with_slot(&mut self, length: usize, off_slot: usize) {
        let len_idx = NUM_LITERAL_OBSERVATION_TYPES + usize::from(length >= 8);
        unsafe {
            *self.new_observations.get_unchecked_mut(len_idx) += 1;
        }

        let off_idx_base = unsafe { *SLOT_TO_OBS_IDX.get_unchecked(off_slot) };
        let off_idx =
            NUM_LITERAL_OBSERVATION_TYPES + NUM_MATCH_OBSERVATION_TYPES + off_idx_base as usize;
        unsafe {
            *self.new_observations.get_unchecked_mut(off_idx) += 1;
        }

        self.num_new_observations += 2;
    }

    fn merge_new_observations(&mut self) {
        for (dst, &src) in self.observations.iter_mut().zip(self.new_observations.iter()) {
            *dst += src;
        }
        self.num_observations += self.num_new_observations;
        self.new_observations.fill(0);
        self.num_new_observations = 0;
    }

    fn do_end_block_check(&self, block_length: usize) -> bool {
        if self.num_observations == 0 || self.num_new_observations == 0 {
            return false;
        }
        let mut old_bits = 0u64;
        let mut new_bits = 0u64;

        let log2_num_obs = bsr32(self.num_observations);
        let log2_num_new_obs = bsr32(self.num_new_observations);

        for i in 0..NUM_OBSERVATION_TYPES {
            let new_obs = self.new_observations[i];
            if new_obs > 0 {
                let log2_obs = bsr32(self.observations[i] + 1);
                let cost_old = log2_num_obs.saturating_sub(log2_obs);
                old_bits += (new_obs as u64) * (cost_old as u64);

                let log2_new_obs = bsr32(new_obs + 1);
                let cost_new = log2_num_new_obs.saturating_sub(log2_new_obs);
                new_bits += (new_obs as u64) * (cost_new as u64);
            }
        }
        (old_bits as i64 - new_bits as i64) > (block_length as i64 / 16)
    }

    #[inline(always)]
    pub(super) fn should_end_block(&mut self, block_length: usize, input_remaining: usize) -> bool {
        if self.num_new_observations < NUM_OBSERVATIONS_PER_BLOCK_CHECK
            && block_length < SOFT_MAX_BLOCK_LENGTH
        {
            return false;
        }

        if input_remaining <= MIN_BLOCK_LENGTH {
            return false;
        }
        if block_length >= SOFT_MAX_BLOCK_LENGTH {
            return true;
        }

        if block_length >= MIN_BLOCK_LENGTH {
            if self.do_end_block_check(block_length) {
                return true;
            }
            self.merge_new_observations();
        }
        false
    }
}
