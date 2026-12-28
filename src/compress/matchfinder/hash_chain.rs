use super::match_len::{MatchLen, MatchLenStrategy, get_match_len_strategy, match_len_fast};
use super::{MATCHFINDER_WINDOW_SIZE, dispatch_match_len};
use crate::common::*;
use std::cmp::min;

const HASH3_ORDER: usize = 15;
const HASH3_SIZE: usize = 1 << HASH3_ORDER;
const HASH4_ORDER: usize = 16;
const HASH4_SIZE: usize = 1 << HASH4_ORDER;
const HASH_MULT: u32 = 0x1E35_A7BD;

/// Hash-chain match finder combining a direct-mapped 3-byte table with a chained 4-byte table.
/// Separating 3-byte matches avoids wasting chain depth on short trigram collisions in text/code.
pub struct MatchFinder {
    pub hash3_tab: Vec<i32>,
    pub hash4_tab: Vec<i32>,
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
            hash3_tab: vec![-1; HASH3_SIZE],
            hash4_tab: vec![-1; HASH4_SIZE],
            prev_tab: vec![0; MATCHFINDER_WINDOW_SIZE],
            base_offset: 0,
            match_len: get_match_len_strategy(),
        }
    }

    pub fn reset(&mut self) {
        self.hash3_tab.fill(-1);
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

        let abs_pos = self.base_offset + pos;
        let min_valid_pos = self
            .base_offset
            .max(abs_pos.saturating_sub(DEFLATE_MAX_MATCH_OFFSET)) as i32;
        let src = data.as_ptr().add(pos);

        if pos + 4 > data.len() {
            let v3 = (src.read() as u32)
                | ((src.add(1).read() as u32) << 8)
                | ((src.add(2).read() as u32) << 16);
            let h3 = (v3.wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
            let cur3 = *self.hash3_tab.get_unchecked(h3);
            *self.hash3_tab.get_unchecked_mut(h3) = abs_pos as i32;
            if cur3 >= min_valid_pos {
                let p_abs = cur3 as usize;
                let p_rel = p_abs - self.base_offset;
                let match_ptr = data.as_ptr().add(p_rel);
                let m3 = if p_rel + 4 <= data.len() {
                    u32::from_le((match_ptr as *const u32).read_unaligned()) & 0xFFFFFF
                } else {
                    (match_ptr.read() as u32)
                        | ((match_ptr.add(1).read() as u32) << 8)
                        | ((match_ptr.add(2).read() as u32) << 16)
                };
                if m3 == v3 {
                    let offset = abs_pos - p_abs;
                    on_match(3, offset);
                    return (3, offset);
                }
            }
            return (0, 0);
        }

        let src_val_4 = (src as *const u32).read_unaligned();
        let v4_le = u32::from_le(src_val_4);
        let v3 = v4_le & 0xFFFFFF;
        let h3 = (v3.wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
        let h4 = (v4_le.wrapping_mul(HASH_MULT) >> (32 - HASH4_ORDER)) as usize;

        let cur3 = *self.hash3_tab.get_unchecked(h3);
        *self.hash3_tab.get_unchecked_mut(h3) = abs_pos as i32;

        let cur4 = *self.hash4_tab.get_unchecked(h4);
        *self.hash4_tab.get_unchecked_mut(h4) = abs_pos as i32;

        let prev_val = if cur4 >= min_valid_pos {
            (abs_pos - (cur4 as usize)) as u16
        } else {
            0
        };
        *self
            .prev_tab
            .get_unchecked_mut(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) = prev_val;

        let mut best_len = 0;
        let mut best_offset = 0;

        if cur3 >= min_valid_pos {
            let p_abs = cur3 as usize;
            let p_rel = p_abs - self.base_offset;
            let match_ptr = data.as_ptr().add(p_rel);
            let m3 = u32::from_le((match_ptr as *const u32).read_unaligned()) & 0xFFFFFF;
            if m3 == v3 {
                best_len = 3;
                best_offset = abs_pos - p_abs;
                on_match(3, best_offset);
            }
        }

        if cur4 < min_valid_pos {
            return (best_len, best_offset);
        }

        let mut depth = 0;
        let mut cur_pos_i32 = cur4;
        let max_len = min(DEFLATE_MAX_MATCH_LEN, data.len() - pos);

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
                true
            };
            if match_ok && (match_ptr as *const u32).read_unaligned() == src_val_4 {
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
            }

            // Do not read the ring slot just overwritten by `abs_pos` when offset == 32768.
            if offset == DEFLATE_MAX_MATCH_OFFSET {
                break;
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
            let abs_pos = self.base_offset + pos;
            if pos + 4 <= data.len() {
                let v4_le = u32::from_le((src as *const u32).read_unaligned());
                let h3 = ((v4_le & 0xFFFFFF).wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
                let h4 = (v4_le.wrapping_mul(HASH_MULT) >> (32 - HASH4_ORDER)) as usize;
                *self.hash3_tab.get_unchecked_mut(h3) = abs_pos as i32;
                let cur4 = *self.hash4_tab.get_unchecked(h4);
                *self.hash4_tab.get_unchecked_mut(h4) = abs_pos as i32;
                let val = if cur4 != -1 && (cur4 as usize) >= self.base_offset {
                    let prev_offset = abs_pos - (cur4 as usize);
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
            } else {
                let v3 = (src.read() as u32)
                    | ((src.add(1).read() as u32) << 8)
                    | ((src.add(2).read() as u32) << 16);
                let h3 = (v3.wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
                *self.hash3_tab.get_unchecked_mut(h3) = abs_pos as i32;
            }
        }
    }

    pub fn skip_positions(&mut self, data: &[u8], pos: usize, count: usize) {
        if count == 0 {
            return;
        }

        let end_limit = data.len().saturating_sub(4);
        let batch_count = if pos <= end_limit {
            min(count, end_limit + 1 - pos)
        } else {
            0
        };
        let batch_count = if data.len() < 4 { 0 } else { batch_count };

        unsafe {
            let mut ptr = data.as_ptr().add(pos);
            let end_ptr = ptr.add(batch_count);
            let mut abs_pos = self.base_offset + pos;

            while ptr < end_ptr {
                let v4_le = u32::from_le((ptr as *const u32).read_unaligned());
                let h3 = ((v4_le & 0xFFFFFF).wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
                let h4 = (v4_le.wrapping_mul(HASH_MULT) >> (32 - HASH4_ORDER)) as usize;

                *self.hash3_tab.get_unchecked_mut(h3) = abs_pos as i32;

                let cur4 = *self.hash4_tab.get_unchecked(h4);
                *self.hash4_tab.get_unchecked_mut(h4) = abs_pos as i32;

                let val = if cur4 != -1 && (cur4 as usize) >= self.base_offset {
                    let prev_offset = abs_pos - (cur4 as usize);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_chain_exact_window_boundary_and_dedup() {
        let mut mf = MatchFinder::new();
        let mut rng = 0x1234_5678u32;
        let mut data: Vec<u8> = (0..(DEFLATE_MAX_MATCH_OFFSET + 64))
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                rng as u8
            })
            .collect();
        data[16..24].copy_from_slice(b"ABCD1234");
        data[24] = b'!';
        data[DEFLATE_MAX_MATCH_OFFSET + 16..DEFLATE_MAX_MATCH_OFFSET + 24]
            .copy_from_slice(b"ABCD1234");
        data[DEFLATE_MAX_MATCH_OFFSET + 24] = b'?';
        // Verify tail length-3 match works when pos + 4 > data.len().
        let tail_pos = data.len() - 3;
        data[tail_pos - 10..tail_pos - 7].copy_from_slice(b"QZR");
        data[tail_pos..tail_pos + 3].copy_from_slice(b"QZR");

        // Advance past DEFLATE_MAX_MATCH_OFFSET so cur_pos_i32 > 32768 at the boundary check.
        mf.advance(40_000);
        mf.prepare(data.len());
        mf.skip_positions(&data, 0, DEFLATE_MAX_MATCH_OFFSET + 16);
        let mut matches = Vec::new();
        let (len, off) =
            mf.find_matches(&data, DEFLATE_MAX_MATCH_OFFSET + 16, 64, 258, &mut matches);
        assert_eq!(len, 8);
        assert_eq!(off, DEFLATE_MAX_MATCH_OFFSET);
        let max_off = DEFLATE_MAX_MATCH_OFFSET as u16;
        assert_eq!(matches.last(), Some(&(8, max_off)));

        mf.skip_positions(
            &data,
            DEFLATE_MAX_MATCH_OFFSET + 17,
            tail_pos - (DEFLATE_MAX_MATCH_OFFSET + 17),
        );
        let (tlen, toff) = mf.find_match(&data, tail_pos, 64, 258);
        assert_eq!((tlen, toff), (3, 10));
    }
}
