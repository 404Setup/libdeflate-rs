use super::match_len::{get_match_len_strategy, MatchLenStrategy};
use super::{dispatch_match_len, MATCHFINDER_HASH_ORDER, MATCHFINDER_HASH_SIZE};
use crate::common::*;
use std::cmp::min;

pub struct HtMatchFinder {
    pub hash_tab: Vec<i32>,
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
            hash_tab: vec![-1; MATCHFINDER_HASH_SIZE],
            base_offset: 0,
            match_len: get_match_len_strategy(),
        }
    }

    pub fn reset(&mut self) {
        self.hash_tab.fill(-1);
        self.base_offset = 0;
    }

    pub fn prepare(&mut self, len: usize) {
        if self.base_offset.saturating_add(len) > i32::MAX as usize {
            self.reset();
        }
    }

    pub fn advance(&mut self, len: usize) {
        self.base_offset += len;
    }

    pub fn find_match(&mut self, data: &[u8], pos: usize) -> (usize, usize) {
        if pos.checked_add(3).is_none_or(|end| end > data.len()) {
            return (0, 0);
        }

        let safe_to_read_u32 = pos + 4 <= data.len();

        unsafe {
            let src = data.as_ptr().add(pos);
            let src_val = if safe_to_read_u32 {
                u32::from_le((src as *const u32).read_unaligned()) & 0xFFFFFF
            } else {
                (src.read() as u32)
                    | ((src.add(1).read() as u32) << 8)
                    | ((src.add(2).read() as u32) << 16)
            };

            let h = (src_val.wrapping_mul(0x1E35A7BD)) >> (32 - MATCHFINDER_HASH_ORDER);
            let abs_pos = self.base_offset + pos;
            let h_idx = h as usize;
            let cur_pos = *self.hash_tab.get_unchecked(h_idx);
            *self.hash_tab.get_unchecked_mut(h_idx) = abs_pos as i32;

            if cur_pos == -1 || (cur_pos as usize) < self.base_offset {
                return (0, 0);
            }

            let p_abs = cur_pos as usize;
            if p_abs > abs_pos {
                return (0, 0);
            }
            let offset = abs_pos - p_abs;
            if offset > DEFLATE_MAX_MATCH_OFFSET || offset == 0 {
                return (0, 0);
            }

            let p_rel = p_abs - self.base_offset;
            let match_ptr = data.as_ptr().add(p_rel);

            let match_val = if safe_to_read_u32 || p_rel + 4 <= data.len() {
                u32::from_le((match_ptr as *const u32).read_unaligned()) & 0xFFFFFF
            } else {
                (match_ptr.read() as u32)
                    | ((match_ptr.add(1).read() as u32) << 8)
                    | ((match_ptr.add(2).read() as u32) << 16)
            };

            if src_val == match_val {
                let max_len = min(DEFLATE_MAX_MATCH_LEN, data.len() - pos);
                let len = dispatch_match_len!(self.match_len, M => {
                    match_len_fast::<M>(match_ptr, src, max_len, 3)
                });
                return (len, offset);
            }
        }
        (0, 0)
    }

    pub fn skip_match(&mut self, data: &[u8], pos: usize) {
        if pos.checked_add(3).is_none_or(|end| end > data.len()) {
            return;
        }
        unsafe {
            let src = data.as_ptr().add(pos);
            let src_val = if pos + 4 <= data.len() {
                u32::from_le((src as *const u32).read_unaligned()) & 0xFFFFFF
            } else {
                (src.read() as u32)
                    | ((src.add(1).read() as u32) << 8)
                    | ((src.add(2).read() as u32) << 16)
            };
            let h = (src_val.wrapping_mul(0x1E35A7BD)) >> (32 - MATCHFINDER_HASH_ORDER);
            let abs_pos = self.base_offset + pos;
            *self.hash_tab.get_unchecked_mut(h as usize) = abs_pos as i32;
        }
    }

    pub fn skip_positions(&mut self, _data: &[u8], _pos: usize, _count: usize) {}
}
