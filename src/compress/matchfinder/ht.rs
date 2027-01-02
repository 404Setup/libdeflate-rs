use super::match_len::{get_match_len_strategy, MatchLenStrategy};
use super::dispatch_match_len;
use crate::common::*;
use std::cmp::min;

const HT_HASH_ORDER: usize = 14;
const HT_HASH_SIZE: usize = 1 << HT_HASH_ORDER;
const HT_HASH_MULT: u32 = 0x1E35_A7BD;

/// 2-way 4-byte hash table match finder (128 KiB total, fits cleanly in L2 cache).
pub struct HtMatchFinder {
    pub hash_tab: Vec<[i32; 2]>,
    pub base_offset: usize,
    pub(super) match_len: MatchLenStrategy,
}

impl Default for HtMatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl HtMatchFinder {
    pub fn new() -> Self {
        Self {
            hash_tab: vec![[-1; 2]; HT_HASH_SIZE],
            base_offset: 0,
            match_len: get_match_len_strategy(),
        }
    }

    pub fn reset(&mut self) {
        self.hash_tab.fill([-1; 2]);
        self.base_offset = 0;
    }

    pub fn prepare(&mut self, len: usize) {
        if self.base_offset.saturating_add(len) > i32::MAX as usize {
            self.reset();
        }
    }

    pub fn advance(&mut self, len: usize) {
        self.base_offset = self.base_offset.saturating_add(len);
    }

    pub fn find_match(&mut self, data: &[u8], pos: usize) -> (usize, usize) {
        if pos.checked_add(4).is_none_or(|end| end > data.len()) {
            return (0, 0);
        }

        unsafe {
            let src = data.as_ptr().add(pos);
            let src_val = (src as *const u32).read_unaligned();
            let h = (u32::from_le(src_val).wrapping_mul(HT_HASH_MULT)) >> (32 - HT_HASH_ORDER);
            let abs_pos = self.base_offset + pos;
            let entry = self.hash_tab.get_unchecked_mut(h as usize);
            let c0 = entry[0];
            let c1 = entry[1];
            *entry = [abs_pos as i32, c0];

            let max_len = min(DEFLATE_MAX_MATCH_LEN, data.len() - pos);
            let min_valid = self
                .base_offset
                .max(abs_pos.saturating_sub(DEFLATE_MAX_MATCH_OFFSET));

            let mut best_len = 0usize;
            let mut best_off = 0usize;

            if c0 >= 0 {
                let p_abs = c0 as usize;
                if p_abs >= min_valid && p_abs < abs_pos {
                    let match_ptr = data.as_ptr().add(p_abs - self.base_offset);
                    if (match_ptr as *const u32).read_unaligned() == src_val {
                        best_len = dispatch_match_len!(self.match_len, M => {
                            match_len_fast::<M>(match_ptr, src, max_len, 4)
                        });
                        best_off = abs_pos - p_abs;
                        if best_len >= 32 {
                            return (best_len, best_off);
                        }
                    }
                }
            }

            if c1 >= 0 {
                let p_abs = c1 as usize;
                if p_abs >= min_valid && p_abs < abs_pos {
                    let match_ptr = data.as_ptr().add(p_abs - self.base_offset);
                    if (match_ptr as *const u32).read_unaligned() == src_val {
                        let len = dispatch_match_len!(self.match_len, M => {
                            match_len_fast::<M>(match_ptr, src, max_len, 4)
                        });
                        if len > best_len {
                            best_len = len;
                            best_off = abs_pos - p_abs;
                        }
                    }
                }
            }

            (best_len, best_off)
        }
    }

    pub fn skip_match(&mut self, data: &[u8], pos: usize) {
        if pos.checked_add(4).is_none_or(|end| end > data.len()) {
            return;
        }
        unsafe {
            let src = data.as_ptr().add(pos);
            let src_val = u32::from_le((src as *const u32).read_unaligned());
            let h = (src_val.wrapping_mul(HT_HASH_MULT)) >> (32 - HT_HASH_ORDER);
            let abs_pos = self.base_offset + pos;
            let entry = self.hash_tab.get_unchecked_mut(h as usize);
            *entry = [abs_pos as i32, entry[0]];
        }
    }

    pub fn skip_positions(&mut self, data: &[u8], pos: usize, count: usize) {
        let end_limit = data.len().saturating_sub(4);
        if data.len() < 4 || pos > end_limit || count == 0 {
            return;
        }
        let n = min(count, end_limit + 1 - pos).min(2);
        unsafe {
            let mut ptr = data.as_ptr().add(pos);
            let tab = self.hash_tab.as_mut_ptr();
            for abs_pos in (self.base_offset + pos..).take(n) {
                let src_val = u32::from_le((ptr as *const u32).read_unaligned());
                let h = ((src_val.wrapping_mul(HT_HASH_MULT)) >> (32 - HT_HASH_ORDER)) as usize;
                let entry = tab.add(h);
                let prev = (*entry)[0];
                *entry = [abs_pos as i32, prev];
                ptr = ptr.add(1);
            }
        }
    }
}
