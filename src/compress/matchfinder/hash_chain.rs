use super::match_len::{MatchLen, MatchLenStrategy, get_match_len_strategy, match_len_fast};
use super::{
    MATCHFINDER_HASH_ORDER, MATCHFINDER_HASH_SIZE, MATCHFINDER_WINDOW_SIZE, dispatch_match_len,
};
use crate::common::*;
use std::cmp::min;

pub struct MatchFinder {
    pub hash_tab: Vec<i32>,
    pub prev_tab: Vec<u16>,
    pub base_offset: usize,
    pub(super) match_len: MatchLenStrategy,
}

impl Default for MatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl MatchFinder {
    pub fn new() -> Self {
        Self {
            hash_tab: vec![-1; MATCHFINDER_HASH_SIZE],
            prev_tab: vec![0; MATCHFINDER_WINDOW_SIZE],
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

    #[inline(always)]
    unsafe fn find_match_impl<F, M: MatchLen>(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
        mut on_match: F,
    ) -> (usize, usize)
    where
        F: FnMut(usize, usize),
    {
        if pos.checked_add(3).is_none_or(|end| end > data.len()) {
            return (0, 0);
        }

        let safe_to_read_u32 = pos + 4 <= data.len();
        let src = data.as_ptr().add(pos);
        let (src_val, src_val_4) = if safe_to_read_u32 {
            let v4 = (src as *const u32).read_unaligned();
            (u32::from_le(v4) & 0xFFFFFF, v4)
        } else {
            let v3 = (src.read() as u32)
                | ((src.add(1).read() as u32) << 8)
                | ((src.add(2).read() as u32) << 16);
            (v3, 0)
        };

        let h = (src_val.wrapping_mul(0x1E35A7BD)) >> (32 - MATCHFINDER_HASH_ORDER);
        let abs_pos = self.base_offset + pos;
        let h_idx = h as usize;
        let cur_pos = *self.hash_tab.get_unchecked(h_idx);
        *self.hash_tab.get_unchecked_mut(h_idx) = abs_pos as i32;

        if cur_pos == -1 || (cur_pos as usize) < self.base_offset {
            *self
                .prev_tab
                .get_unchecked_mut(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) = 0;
            return (0, 0);
        }

        let prev_offset = abs_pos - (cur_pos as usize);
        *self
            .prev_tab
            .get_unchecked_mut(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) =
            if prev_offset > DEFLATE_MAX_MATCH_OFFSET {
                0
            } else {
                prev_offset as u16
            };

        let mut best_len = 0;
        let mut best_offset = 0;
        let mut depth = 0;
        let mut cur_pos_i32 = cur_pos;
        let max_len = min(DEFLATE_MAX_MATCH_LEN, data.len() - pos);
        let min_valid_pos = self
            .base_offset
            .max(abs_pos.saturating_sub(DEFLATE_MAX_MATCH_OFFSET)) as i32;

        while cur_pos_i32 >= min_valid_pos && depth < max_depth {
            let p_abs = cur_pos_i32 as usize;
            let offset = abs_pos - p_abs;

            let p_rel = p_abs - self.base_offset;
            let match_ptr = data.as_ptr().add(p_rel);

            if pos + best_len >= data.len() {
                break;
            }

            let match_ok = if best_len >= 4 {
                (match_ptr.add(best_len - 3) as *const u32).read_unaligned()
                    == (src.add(best_len - 3) as *const u32).read_unaligned()
            } else {
                best_len < 3 || *match_ptr.add(best_len) == *src.add(best_len)
            };
            if match_ok {
                if safe_to_read_u32 {
                    let match_val_4 = (match_ptr as *const u32).read_unaligned();
                    if match_val_4 == src_val_4 {
                        // First 4 bytes are already proven equal.
                        let len = match_len_fast::<M>(match_ptr, src, max_len, 4);
                        if len > best_len {
                            best_len = len;
                            best_offset = offset;
                            on_match(len, offset);
                            if len >= nice_len || len == DEFLATE_MAX_MATCH_LEN {
                                break;
                            }
                        }
                    } else if best_len < 3 && (u32::from_le(match_val_4) & 0xFFFFFF) == src_val {
                        best_len = 3;
                        best_offset = offset;
                        on_match(3, offset);
                    }
                } else {
                    let match_val = if p_rel + 4 <= data.len() {
                        u32::from_le((match_ptr as *const u32).read_unaligned()) & 0xFFFFFF
                    } else {
                        (match_ptr.read() as u32)
                            | ((match_ptr.add(1).read() as u32) << 8)
                            | ((match_ptr.add(2).read() as u32) << 16)
                    };
                    if match_val == src_val {
                        let len = match_len_fast::<M>(match_ptr, src, max_len, 3);
                        if len > best_len {
                            best_len = len;
                            best_offset = offset;
                            on_match(len, offset);
                            if len >= nice_len || len == DEFLATE_MAX_MATCH_LEN {
                                break;
                            }
                        }
                    }
                }
            }

            let prev_offset_val = *self
                .prev_tab
                .get_unchecked(p_abs & (MATCHFINDER_WINDOW_SIZE - 1));
            if prev_offset_val == 0 || prev_offset_val as i32 > cur_pos_i32 {
                break;
            }
            cur_pos_i32 -= prev_offset_val as i32;
            depth += 1;
        }

        (best_len, best_offset)
    }

    pub fn find_matches(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
        matches: &mut Vec<(u16, u16)>,
    ) -> (usize, usize) {
        matches.clear();
        let mut on_match = |len: usize, offset: usize| {
            if len >= 3 {
                matches.push((len as u16, offset as u16));
            }
        };
        dispatch_match_len!(self.match_len, M => unsafe {
            self.find_match_impl::<_, M>(data, pos, max_depth, nice_len, &mut on_match)
        })
    }

    pub fn find_match(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
    ) -> (usize, usize) {
        let mut on_match = |_: usize, _: usize| {};
        dispatch_match_len!(self.match_len, M => unsafe {
            self.find_match_impl::<_, M>(data, pos, max_depth, nice_len, &mut on_match)
        })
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
            let cur_pos = *self.hash_tab.get_unchecked(h as usize);
            *self.hash_tab.get_unchecked_mut(h as usize) = abs_pos as i32;

            let val = if cur_pos != -1 && (cur_pos as usize) >= self.base_offset {
                let prev_offset = abs_pos - (cur_pos as usize);
                if prev_offset > DEFLATE_MAX_MATCH_OFFSET {
                    0
                } else {
                    prev_offset as u16
                }
            } else {
                0
            };
            *self
                .prev_tab
                .get_unchecked_mut(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) = val;
        }
    }

    pub fn skip_positions(&mut self, data: &[u8], pos: usize, count: usize) {
        if count == 0 {
            return;
        }

        let end_limit = data.len().saturating_sub(3);
        let batch_count = if pos < end_limit {
            min(count, end_limit - pos)
        } else {
            0
        };

        unsafe {
            let mut ptr = data.as_ptr().add(pos);
            let end_ptr = ptr.add(batch_count);
            let mut abs_pos = self.base_offset + pos;

            while ptr < end_ptr {
                let src_val = u32::from_le((ptr as *const u32).read_unaligned()) & 0xFFFFFF;
                let h = (src_val.wrapping_mul(0x1E35A7BD)) >> (32 - MATCHFINDER_HASH_ORDER);
                let h_idx = h as usize;

                let cur_pos = *self.hash_tab.get_unchecked(h_idx);
                *self.hash_tab.get_unchecked_mut(h_idx) = abs_pos as i32;

                let val = if cur_pos != -1 && (cur_pos as usize) >= self.base_offset {
                    let prev_offset = abs_pos - (cur_pos as usize);
                    if prev_offset > DEFLATE_MAX_MATCH_OFFSET {
                        0
                    } else {
                        prev_offset as u16
                    }
                } else {
                    0
                };
                *self
                    .prev_tab
                    .get_unchecked_mut(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) = val;

                ptr = ptr.add(1);
                abs_pos += 1;
            }
        }

        for i in batch_count..count {
            self.skip_match(data, pos + i);
        }
    }
}
