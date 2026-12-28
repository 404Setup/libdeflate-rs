use super::match_len::{MatchLen, MatchLenStrategy, get_match_len_strategy, match_len_fast};
use super::{MATCHFINDER_WINDOW_SIZE, dispatch_match_len};
use crate::common::*;
use std::cmp::min;

trait MatchVisitor {
    fn on_hash3_match(&mut self, len: usize, offset: usize);
    fn on_match(&mut self, len: usize, offset: usize);
}

struct BestMatchVisitor {
    best_len: usize,
    best_offset: usize,
}

impl MatchVisitor for BestMatchVisitor {
    #[inline(always)]
    fn on_hash3_match(&mut self, len: usize, offset: usize) {
        self.best_len = len;
        self.best_offset = offset;
    }

    #[inline(always)]
    fn on_match(&mut self, len: usize, offset: usize) {
        if len > self.best_len {
            self.best_len = len;
            self.best_offset = offset;
        }
    }
}

struct AllMatchesVisitor<'a> {
    matches: &'a mut Vec<(u16, u16)>,
    best_len: usize,
}

impl MatchVisitor for AllMatchesVisitor<'_> {
    #[inline(always)]
    fn on_hash3_match(&mut self, len: usize, offset: usize) {
        self.matches.push((len as u16, offset as u16));
    }

    #[inline(always)]
    fn on_match(&mut self, len: usize, offset: usize) {
        if len > self.best_len {
            self.best_len = len;
            self.matches.push((len as u16, offset as u16));
        }
    }
}

struct NoOpVisitor;

impl MatchVisitor for NoOpVisitor {
    #[inline(always)]
    fn on_hash3_match(&mut self, _len: usize, _offset: usize) {}
    #[inline(always)]
    fn on_match(&mut self, _len: usize, _offset: usize) {}
}

pub struct BtMatchFinder {
    pub hash3_tab: Vec<[i32; 2]>,
    pub hash4_tab: Vec<i32>,
    pub child_tab: Vec<[i32; 2]>,
    pub base_offset: usize,
    pub(super) match_len: MatchLenStrategy,
}

impl Default for BtMatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl BtMatchFinder {
    pub fn new() -> Self {
        Self {
            hash3_tab: vec![[-1; 2]; 1 << 16],
            hash4_tab: vec![-1; 1 << 16],
            child_tab: vec![[0; 2]; MATCHFINDER_WINDOW_SIZE],
            base_offset: 0,
            match_len: get_match_len_strategy(),
        }
    }

    pub fn reset(&mut self) {
        self.hash3_tab.fill([-1; 2]);
        self.hash4_tab.fill(-1);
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
    unsafe fn advance_one_byte_generic<M: MatchLen, V: MatchVisitor>(
        &mut self,
        data: &[u8],
        pos: usize,
        max_len: usize,
        nice_len: usize,
        max_depth: usize,
        mut visitor: V,
    ) -> V {
        if pos.checked_add(4).is_none_or(|end| end > data.len()) {
            return visitor;
        }

        let src = data.as_ptr().add(pos);
        let val = src.cast::<u32>().read_unaligned();
        let h3 = ((val.to_le() & 0xFFFFFF).wrapping_mul(0x1E35A7BD) >> 16) as usize;
        let h4 = (val.wrapping_mul(0x1E35A7BD) >> 16) as usize;

        let abs_pos = self.base_offset + pos;
        let cur_node_3 = (*self.hash3_tab.get_unchecked(h3))[0];
        (*self.hash3_tab.get_unchecked_mut(h3))[0] = abs_pos as i32;
        let cur_node_3_2 = (*self.hash3_tab.get_unchecked(h3))[1];
        (*self.hash3_tab.get_unchecked_mut(h3))[1] = cur_node_3;

        let cutoff = (abs_pos as i32).wrapping_sub(MATCHFINDER_WINDOW_SIZE as i32);

        if cur_node_3 != -1 && cur_node_3 > cutoff && (cur_node_3 as usize) >= self.base_offset {
            let p_abs = cur_node_3 as usize;
            let match_ptr = data.as_ptr().add(p_abs - self.base_offset);
            if *match_ptr == *src
                && *match_ptr.add(1) == *src.add(1)
                && *match_ptr.add(2) == *src.add(2)
            {
                visitor.on_hash3_match(3, abs_pos - p_abs);
            } else if cur_node_3_2 != -1
                && cur_node_3_2 > cutoff
                && (cur_node_3_2 as usize) >= self.base_offset
            {
                let p2_abs = cur_node_3_2 as usize;
                let match_ptr_2 = data.as_ptr().add(p2_abs - self.base_offset);
                if *match_ptr_2 == *src
                    && *match_ptr_2.add(1) == *src.add(1)
                    && *match_ptr_2.add(2) == *src.add(2)
                {
                    visitor.on_hash3_match(3, abs_pos - p2_abs);
                }
            }
        }

        let mut cur_node = *self.hash4_tab.get_unchecked(h4);
        *self.hash4_tab.get_unchecked_mut(h4) = abs_pos as i32;

        let child_idx = abs_pos & (MATCHFINDER_WINDOW_SIZE - 1);
        if cur_node == -1 || cur_node <= cutoff || (cur_node as usize) < self.base_offset {
            *self.child_tab.get_unchecked_mut(child_idx) = [-1, -1];
            return visitor;
        }

        let mut depth_remaining = max_depth;
        let mut pending_lt_node = child_idx;
        let mut pending_lt_child = 0;
        let mut pending_gt_node = child_idx;
        let mut pending_gt_child = 1;
        let max_len_clamped = min(max_len, data.len() - pos);

        loop {
            let p_abs = cur_node as usize;
            let p_child_idx = p_abs & (MATCHFINDER_WINDOW_SIZE - 1);
            let match_ptr = data.as_ptr().add(p_abs - self.base_offset);

            let len = match_len_fast::<M>(match_ptr, src, max_len_clamped, 0);
            visitor.on_match(len, abs_pos - p_abs);

            if len >= nice_len || len == max_len_clamped {
                let children = *self.child_tab.get_unchecked(p_child_idx);
                (*self.child_tab.get_unchecked_mut(pending_lt_node))[pending_lt_child] =
                    children[0];
                (*self.child_tab.get_unchecked_mut(pending_gt_node))[pending_gt_child] =
                    children[1];
                return visitor;
            }

            if *match_ptr.add(len) < *src.add(len) {
                (*self.child_tab.get_unchecked_mut(pending_lt_node))[pending_lt_child] = cur_node;
                pending_lt_node = p_child_idx;
                pending_lt_child = 1;
                cur_node = (*self.child_tab.get_unchecked(p_child_idx))[1];
            } else {
                (*self.child_tab.get_unchecked_mut(pending_gt_node))[pending_gt_child] = cur_node;
                pending_gt_node = p_child_idx;
                pending_gt_child = 0;
                cur_node = (*self.child_tab.get_unchecked(p_child_idx))[0];
            }

            if cur_node == -1 || cur_node <= cutoff || (cur_node as usize) < self.base_offset {
                (*self.child_tab.get_unchecked_mut(pending_lt_node))[pending_lt_child] = -1;
                (*self.child_tab.get_unchecked_mut(pending_gt_node))[pending_gt_child] = -1;
                return visitor;
            }

            depth_remaining -= 1;
            if depth_remaining == 0 {
                (*self.child_tab.get_unchecked_mut(pending_lt_node))[pending_lt_child] = -1;
                (*self.child_tab.get_unchecked_mut(pending_gt_node))[pending_gt_child] = -1;
                return visitor;
            }
        }
    }

    pub fn find_match(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
    ) -> (usize, usize) {
        let visitor = BestMatchVisitor {
            best_len: 0,
            best_offset: 0,
        };
        let visitor = dispatch_match_len!(self.match_len, M => unsafe {
            self.advance_one_byte_generic::<M, _>(
                data,
                pos,
                DEFLATE_MAX_MATCH_LEN,
                nice_len,
                max_depth,
                visitor,
            )
        });
        (visitor.best_len, visitor.best_offset)
    }

    pub fn skip_match(&mut self, data: &[u8], pos: usize, max_depth: usize, nice_len: usize) {
        dispatch_match_len!(self.match_len, M => unsafe {
            self.advance_one_byte_generic::<M, _>(
                data,
                pos,
                DEFLATE_MAX_MATCH_LEN,
                nice_len,
                max_depth,
                NoOpVisitor,
            );
        });
    }

    #[inline(always)]
    unsafe fn skip_positions_generic<M: MatchLen>(
        &mut self,
        data: &[u8],
        mut pos: usize,
        count: usize,
        max_depth: usize,
        nice_len: usize,
    ) {
        for _ in 0..count {
            self.advance_one_byte_generic::<M, _>(
                data,
                pos,
                DEFLATE_MAX_MATCH_LEN,
                nice_len,
                max_depth,
                NoOpVisitor,
            );
            pos += 1;
        }
    }

    pub fn skip_positions(
        &mut self,
        data: &[u8],
        pos: usize,
        count: usize,
        max_depth: usize,
        nice_len: usize,
    ) {
        dispatch_match_len!(self.match_len, M => unsafe {
            self.skip_positions_generic::<M>(data, pos, count, max_depth, nice_len);
        });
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
        let visitor = AllMatchesVisitor {
            matches,
            best_len: 3,
        };
        let visitor = dispatch_match_len!(self.match_len, M => unsafe {
            self.advance_one_byte_generic::<M, _>(
                data,
                pos,
                DEFLATE_MAX_MATCH_LEN,
                nice_len,
                max_depth,
                visitor,
            )
        });
        if let Some(&(len, offset)) = visitor.matches.last() {
            (len as usize, offset as usize)
        } else {
            (0, 0)
        }
    }
}
