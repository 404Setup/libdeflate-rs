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

struct PackedMatchesVisitor<'a> {
    out: &'a mut Vec<u32>,
    best_len: usize,
    best_offset: usize,
}

impl MatchVisitor for PackedMatchesVisitor<'_> {
    #[inline(always)]
    fn on_hash3_match(&mut self, len: usize, offset: usize) {
        self.best_len = len;
        self.best_offset = offset;
        self.out.push((len as u32) | ((offset as u32) << 16));
    }

    #[inline(always)]
    fn on_match(&mut self, len: usize, offset: usize) {
        if len > self.best_len {
            self.best_len = len;
            self.best_offset = offset;
            self.out.push((len as u32) | ((offset as u32) << 16));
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
    min_cut_len: usize,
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
            hash3_tab: vec![[-1; 2]; 1 << 15],
            hash4_tab: vec![-1; 1 << 16],
            child_tab: vec![[0; 2]; MATCHFINDER_WINDOW_SIZE],
            base_offset: 0,
            min_cut_len: usize::MAX,
            match_len: get_match_len_strategy(),
        }
    }

    pub fn reset(&mut self) {
        self.hash3_tab.fill([-1; 2]);
        self.hash4_tab.fill(-1);
        self.base_offset = 0;
        self.min_cut_len = usize::MAX;
    }

    pub fn prepare(&mut self, len: usize) {
        if self.base_offset.saturating_add(len) > i32::MAX as usize {
            self.reset();
        }
    }

    pub fn advance(&mut self, len: usize) {
        self.base_offset = self.base_offset.saturating_add(len);
        self.min_cut_len = usize::MAX;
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
        if pos.checked_add(3).is_none_or(|end| end > data.len()) {
            return visitor;
        }

        let src = data.as_ptr().add(pos);
        let abs_pos = self.base_offset + pos;
        let abs_pos_i32 = abs_pos as i32;
        let min_valid_pos = self
            .base_offset
            .max(abs_pos.saturating_sub(MATCHFINDER_WINDOW_SIZE - 1)) as i32;

        if pos + 4 > data.len() {
            let v3 = (src.read() as u32)
                | ((src.add(1).read() as u32) << 8)
                | ((src.add(2).read() as u32) << 16);
            let h3 = (v3.wrapping_mul(0x1E35A7BD) >> 17) as usize;
            let h3_entry = self.hash3_tab.get_unchecked_mut(h3);
            let cur_node_3 = h3_entry[0];
            let cur_node_3_2 = h3_entry[1];
            *h3_entry = [abs_pos_i32, cur_node_3];
            if cur_node_3 >= min_valid_pos && cur_node_3 < abs_pos_i32 {
                let p_abs = cur_node_3 as usize;
                let match_ptr = data.as_ptr().add(p_abs - self.base_offset);
                if *match_ptr == *src
                    && *match_ptr.add(1) == *src.add(1)
                    && *match_ptr.add(2) == *src.add(2)
                {
                    visitor.on_hash3_match(3, abs_pos - p_abs);
                    return visitor;
                }
            }
            if cur_node_3_2 >= min_valid_pos && cur_node_3_2 < abs_pos_i32 {
                let p2_abs = cur_node_3_2 as usize;
                let match_ptr_2 = data.as_ptr().add(p2_abs - self.base_offset);
                if *match_ptr_2 == *src
                    && *match_ptr_2.add(1) == *src.add(1)
                    && *match_ptr_2.add(2) == *src.add(2)
                {
                    visitor.on_hash3_match(3, abs_pos - p2_abs);
                }
            }
            return visitor;
        }

        let val = src.cast::<u32>().read_unaligned().to_le();
        let h3 = ((val & 0xFFFFFF).wrapping_mul(0x1E35A7BD) >> 17) as usize;
        let h4 = (val.wrapping_mul(0x1E35A7BD) >> 16) as usize;

        let h3_entry = self.hash3_tab.get_unchecked_mut(h3);
        let cur_node_3 = h3_entry[0];
        let cur_node_3_2 = h3_entry[1];
        *h3_entry = [abs_pos_i32, cur_node_3];

        if cur_node_3 >= min_valid_pos && cur_node_3 < abs_pos_i32 {
            let p_abs = cur_node_3 as usize;
            let match_ptr = data.as_ptr().add(p_abs - self.base_offset);
            if *match_ptr == *src
                && *match_ptr.add(1) == *src.add(1)
                && *match_ptr.add(2) == *src.add(2)
            {
                visitor.on_hash3_match(3, abs_pos - p_abs);
            } else if cur_node_3_2 >= min_valid_pos && cur_node_3_2 < abs_pos_i32 {
                let p2_abs = cur_node_3_2 as usize;
                let match_ptr_2 = data.as_ptr().add(p2_abs - self.base_offset);
                if *match_ptr_2 == *src
                    && *match_ptr_2.add(1) == *src.add(1)
                    && *match_ptr_2.add(2) == *src.add(2)
                {
                    visitor.on_hash3_match(3, abs_pos - p2_abs);
                }
            }
        } else if cur_node_3_2 >= min_valid_pos && cur_node_3_2 < abs_pos_i32 {
            let p2_abs = cur_node_3_2 as usize;
            let match_ptr_2 = data.as_ptr().add(p2_abs - self.base_offset);
            if *match_ptr_2 == *src
                && *match_ptr_2.add(1) == *src.add(1)
                && *match_ptr_2.add(2) == *src.add(2)
            {
                visitor.on_hash3_match(3, abs_pos - p2_abs);
            }
        }

        let mut cur_node = *self.hash4_tab.get_unchecked(h4);
        *self.hash4_tab.get_unchecked_mut(h4) = abs_pos_i32;

        let child_base = self.child_tab.as_mut_ptr().cast::<i32>();
        let child_idx = abs_pos & (MATCHFINDER_WINDOW_SIZE - 1);
        let root_ptr = child_base.add(child_idx * 2);
        if cur_node < min_valid_pos || cur_node >= abs_pos_i32 || max_depth == 0 {
            *root_ptr = -1;
            *root_ptr.add(1) = -1;
            return visitor;
        }

        let mut depth_remaining = max_depth;
        let mut pending_lt = root_ptr;
        let mut pending_gt = root_ptr.add(1);
        let mut best_lt_len = 0usize;
        let mut best_gt_len = 0usize;
        let max_len_clamped = min(max_len, data.len() - pos);
        let stop_len = min(nice_len, max_len_clamped);
        let min_cut_len = self.min_cut_len;

        loop {
            let p_abs = cur_node as usize;
            let p_ptr = child_base.add((p_abs & (MATCHFINDER_WINDOW_SIZE - 1)) * 2);
            let match_ptr = data.as_ptr().add(p_abs - self.base_offset);

            let skip = min(min(best_lt_len, best_gt_len), min_cut_len);
            let len = match_len_fast::<M>(match_ptr, src, max_len_clamped, skip);
            visitor.on_match(len, abs_pos - p_abs);

            if len >= stop_len {
                self.min_cut_len = min_cut_len.min(len);
                *pending_lt = *p_ptr;
                *pending_gt = *p_ptr.add(1);
                return visitor;
            }

            if *match_ptr.add(len) < *src.add(len) {
                *pending_lt = cur_node;
                pending_lt = p_ptr.add(1);
                best_lt_len = len;
                cur_node = *pending_lt;
            } else {
                *pending_gt = cur_node;
                pending_gt = p_ptr;
                best_gt_len = len;
                cur_node = *pending_gt;
            }

            if cur_node < min_valid_pos || cur_node >= p_abs as i32 {
                *pending_lt = -1;
                *pending_gt = -1;
                return visitor;
            }

            depth_remaining -= 1;
            if depth_remaining == 0 {
                *pending_lt = -1;
                *pending_gt = -1;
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
            best_len: 2,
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
        if visitor.best_len >= 3 {
            (visitor.best_len, visitor.best_offset)
        } else {
            (0, 0)
        }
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
        pos: usize,
        count: usize,
        max_depth: usize,
        nice_len: usize,
    ) {
        for i in 0..count {
            let Some(p) = pos.checked_add(i) else {
                break;
            };
            self.advance_one_byte_generic::<M, _>(
                data,
                p,
                DEFLATE_MAX_MATCH_LEN,
                nice_len,
                max_depth,
                NoOpVisitor,
            );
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

    pub fn find_matches_packed(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
        out: &mut Vec<u32>,
    ) -> (usize, usize) {
        let visitor = PackedMatchesVisitor {
            out,
            best_len: 2,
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
        if visitor.best_len >= 3 {
            (visitor.best_len, visitor.best_offset)
        } else {
            (0, 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bt_max_depth_zero_and_varying_nice_len() {
        let mut bt = BtMatchFinder::new();
        let data = b"abcdefghijklmnop_abcdefghijklmnop_abcdefghijklmnop";
        bt.prepare(data.len());
        assert_eq!(bt.find_match(data, 0, 0, 258), (0, 0));
        let (len, off) = bt.find_match(data, 17, 0, 258);
        assert_eq!((len, off), (3, 17));

        // Lower nice_len mid-stream and then raise it again; full match length must remain sound.
        let mut bt2 = BtMatchFinder::new();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ!");
        buf.extend_from_slice(b"ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ?");
        buf.extend_from_slice(b"ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ@");
        bt2.prepare(buf.len());
        assert_eq!(bt2.find_match(&buf, 0, 32, 258), (0, 0));
        let (l1, o1) = bt2.find_match(&buf, 33, 32, 8);
        assert!(l1 >= 8 && o1 == 33);
        let (l2, o2) = bt2.find_match(&buf, 66, 32, 258);
        assert_eq!((l2, o2), (32, 33));
        bt2.reset();
    }

    #[test]
    fn test_bt_find_matches_dedups_hash3_and_hash4_len3() {
        // Find two 4-byte prefixes whose first 3 bytes match, 4th differs, and h4 collides.
        let h4 = |b: [u8; 4]| (u32::from_le_bytes(b).wrapping_mul(0x1E35A7BD) >> 16) as usize;
        let base = [b'a', b'b', b'c', 0u8];
        let base_h4 = h4(base);
        let mut collide = None;
        for d in 1u8..=255 {
            if h4([b'a', b'b', b'c', d]) == base_h4 {
                collide = Some([b'a', b'b', b'c', d]);
                break;
            }
        }
        // Always test the collision case when one exists (and otherwise test distinct len-3 match).
        let mut bt = BtMatchFinder::new();
        let mut matches = Vec::new();
        if let Some(c) = collide {
            let mut data = Vec::new();
            data.extend_from_slice(&base);
            data.extend_from_slice(b"____");
            data.extend_from_slice(&c);
            data.extend_from_slice(b"____");
            bt.prepare(data.len());
            bt.find_match(&data, 0, 32, 258);
            let (best_len, best_off) = bt.find_matches_packed(&data, 8, 32, 258, &mut matches);
            assert_eq!((best_len, best_off), (3, 8));
            assert_eq!(matches, vec![3u32 | (8u32 << 16)]);
        } else {
            let data = b"abcX____abcY____";
            bt.prepare(data.len());
            bt.find_match(data, 0, 32, 258);
            let (best_len, best_off) = bt.find_matches_packed(data, 8, 32, 258, &mut matches);
            assert_eq!((best_len, best_off), (3, 8));
            assert_eq!(matches, vec![3u32 | (8u32 << 16)]);
        }
    }

    #[test]
    fn test_bt_trailing_len3_and_prefix_skip_parity() {
        let mut bt = BtMatchFinder::new();
        let data = b"XYZ___12345___XYZ";
        bt.prepare(data.len());
        for pos in 0..data.len() - 3 {
            bt.find_match(data, pos, 32, 258);
        }
        assert_eq!(bt.find_match(data, data.len() - 3, 32, 258), (3, 14));

        // Force an early cutoff at nice_len=8 with differing tails beyond byte 8,
        // then query with nice_len=64 to confirm min_cut_len prevents invalid prefix skipping.
        let mut bt2 = BtMatchFinder::new();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"AAAAAAAAa000!"); // idx 0: byte 8 = 'a'
        buf.extend_from_slice(b"AAAAAAAAb000!"); // idx 13: byte 8 = 'b', left/right of idx 0
        buf.extend_from_slice(b"AAAAAAAAb111!"); // idx 26: byte 8 = 'b', > idx 13
        buf.extend_from_slice(b"AAAAAAAAa555!"); // idx 39: stops at nice_len=8 against idx 0
        buf.extend_from_slice(b"AAAAAAAAa555?"); // idx 52: full query with nice_len=64
        bt2.prepare(buf.len());
        let mut pos = 0;
        while pos < buf.len() {
            let nl = if pos == 39 { 8 } else { 64 };
            let (l, o) = bt2.find_match(&buf, pos, 64, nl);
            if pos == 52 {
                assert_eq!((l, o), (12, 13));
            }
            pos += 1;
        }
    }

    #[test]
    fn test_bt_find_match_rejects_short_hash4_collisions() {
        // With an odd multiplier, holding bytes 0..2 fixed permutes the upper 16 hash bits,
        // whereas holding byte 0 fixed yields 255 collisions with a 1-byte matching prefix.
        let h4 = |b: [u8; 4]| (u32::from_le_bytes(b).wrapping_mul(0x1E35A7BD) >> 16) as usize;
        let base = [b'A', 0u8, 0u8, 0u8];
        let target_h4 = h4(base);
        let mut collide_len1 = None;
        'outer: for c in 0u8..=255 {
            for d in 0u8..=255 {
                let cand = [b'A', 1u8, c, d];
                if h4(cand) == target_h4 {
                    collide_len1 = Some(cand);
                    break 'outer;
                }
            }
        }
        let cand = collide_len1.expect("16-bit hash4 must have a 1-byte-prefix collision");
        let mut data = Vec::new();
        data.extend_from_slice(&base);
        data.extend_from_slice(b"____");
        data.extend_from_slice(&cand);
        data.extend_from_slice(b"____");

        let mut bt = BtMatchFinder::new();
        bt.prepare(data.len());
        assert_eq!(bt.find_match(&data, 0, 32, 258), (0, 0));
        assert_eq!(bt.find_match(&data, 8, 32, 258), (0, 0));

        // Verify advance() resets min_cut_len for subsequent blocks.
        bt.min_cut_len = 4;
        bt.advance(data.len());
        assert_eq!(bt.min_cut_len, usize::MAX);
    }

    #[test]
    fn test_bt_duplicate_pos_and_skip_overflow() {
        let mut bt = BtMatchFinder::new();
        let data = b"abcdefabcdefabcdef";
        bt.prepare(data.len());
        assert_eq!(bt.find_match(data, 6, 32, 258), (0, 0));
        // Re-querying the same or an earlier position must not self-loop, underflow, or yield offset 0.
        assert_eq!(bt.find_match(data, 6, 32, 258), (0, 0));
        assert_eq!(bt.find_match(data, 0, 32, 258), (0, 0));
        assert_eq!(bt.find_match(data, 6, 32, 258), (12, 6));
        // Second query at pos 6 skips self (6) in hash3_tab[0] and legitimately finds pos 0 in hash3_tab[1].
        assert_eq!(bt.find_match(data, 6, 32, 258), (3, 6));
        // Tail len-3 path at duplicate position.
        let tail = data.len() - 3;
        assert_eq!(bt.find_match(data, tail, 32, 258), (0, 0));
        assert_eq!(bt.find_match(data, tail, 32, 258), (0, 0));
        // skip_positions near usize::MAX must not overflow.
        bt.skip_positions(data, usize::MAX - 1, 8, 32, 258);
        bt.skip_positions(data, usize::MAX, 4, 32, 258);
    }
}
