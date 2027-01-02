use super::match_len::{MatchLen, MatchLenStrategy, get_match_len_strategy, match_len_fast};
use super::{MATCHFINDER_WINDOW_SIZE, dispatch_match_len};
use crate::common::*;
use std::cmp::min;

const HASH3_ORDER: usize = 14;
const HASH3_SIZE: usize = 1 << HASH3_ORDER;
const HASH4_ORDER: usize = 16;
const HASH4_SIZE: usize = 1 << HASH4_ORDER;
const HASH_MULT: u32 = 0x1E35_A7BD;
const HASH_SLIDE_STEP: usize = 32767;
const HASH_EMPTY: i16 = i16::MIN;

/// Saturating-subtracts `32767` from every entry in `slice` so valid positions stay
/// strictly above `i16::MIN` (`-32768` remains the empty sentinel).
#[inline]
fn slide_i16_tab(slice: &mut [i16]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let sub = _mm256_set1_epi16(HASH_SLIDE_STEP as i16);
        let mut ptr = slice.as_mut_ptr();
        let mut rem = slice.len();
        while rem >= 16 {
            let v = _mm256_loadu_si256(ptr as *const __m256i);
            _mm256_storeu_si256(ptr as *mut __m256i, _mm256_subs_epi16(v, sub));
            ptr = ptr.add(16);
            rem -= 16;
        }
        for i in 0..rem {
            let p = ptr.add(i);
            *p = (*p).saturating_sub(HASH_SLIDE_STEP as i16);
        }
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        target_feature = "sse2"
    ))]
    unsafe {
        use core::arch::x86_64::*;
        let sub = _mm_set1_epi16(HASH_SLIDE_STEP as i16);
        let mut ptr = slice.as_mut_ptr();
        let mut rem = slice.len();
        while rem >= 8 {
            let v = _mm_loadu_si128(ptr as *const __m128i);
            _mm_storeu_si128(ptr as *mut __m128i, _mm_subs_epi16(v, sub));
            ptr = ptr.add(8);
            rem -= 8;
        }
        for i in 0..rem {
            let p = ptr.add(i);
            *p = (*p).saturating_sub(HASH_SLIDE_STEP as i16);
        }
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        let sub = vdupq_n_s16(HASH_SLIDE_STEP as i16);
        let mut ptr = slice.as_mut_ptr();
        let mut rem = slice.len();
        while rem >= 8 {
            let v = vld1q_s16(ptr);
            vst1q_s16(ptr, vqsubq_s16(v, sub));
            ptr = ptr.add(8);
            rem -= 8;
        }
        for i in 0..rem {
            let p = ptr.add(i);
            *p = (*p).saturating_sub(HASH_SLIDE_STEP as i16);
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let sub = i16x8_splat(HASH_SLIDE_STEP as i16);
        let mut ptr = slice.as_mut_ptr();
        let mut rem = slice.len();
        while rem >= 8 {
            let v = v128_load(ptr as *const v128);
            v128_store(ptr as *mut v128, i16x8_sub_sat(v, sub));
            ptr = ptr.add(8);
            rem -= 8;
        }
        for i in 0..rem {
            let p = ptr.add(i);
            *p = (*p).saturating_sub(HASH_SLIDE_STEP as i16);
        }
        return;
    }

    #[allow(unreachable_code)]
    for v in slice.iter_mut() {
        *v = v.saturating_sub(HASH_SLIDE_STEP as i16);
    }
}

/// Hash-chain match finder combining a direct-mapped 3-byte table (32 KiB) with a chained
/// 4-byte table (128 KiB) and relative previous-offset ring (64 KiB) = 224 KiB total,
/// fitting cleanly within a 256 KiB L2 cache.
pub struct MatchFinder {
    pub hash3_tab: Vec<i16>,
    pub hash4_tab: Vec<i16>,
    pub prev_tab: Vec<u16>,
    pub base_offset: usize,
    hash_base: usize,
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
            hash3_tab: vec![HASH_EMPTY; HASH3_SIZE],
            hash4_tab: vec![HASH_EMPTY; HASH4_SIZE],
            prev_tab: vec![0; MATCHFINDER_WINDOW_SIZE],
            base_offset: 0,
            hash_base: 0,
            match_len: get_match_len_strategy(),
        }
    }

    pub fn reset(&mut self) {
        self.hash3_tab.fill(HASH_EMPTY);
        self.hash4_tab.fill(HASH_EMPTY);
        self.base_offset = 0;
        self.hash_base = 0;
    }

    #[cold]
    fn slide(&mut self) {
        slide_i16_tab(&mut self.hash3_tab);
        slide_i16_tab(&mut self.hash4_tab);
        self.hash_base += HASH_SLIDE_STEP;
    }

    #[inline(always)]
    fn ensure_hash_range(&mut self, abs_pos: usize) {
        while abs_pos - self.hash_base > HASH_SLIDE_STEP {
            self.slide();
        }
    }

    pub fn prepare(&mut self, len: usize) {
        if self.base_offset.saturating_add(len) > i32::MAX as usize {
            self.reset();
        }
    }

    pub fn advance(&mut self, len: usize) {
        self.base_offset = self.base_offset.saturating_add(len);
        if self.base_offset < self.hash_base
            || self.base_offset - self.hash_base > HASH_SLIDE_STEP * 2
        {
            self.hash3_tab.fill(HASH_EMPTY);
            self.hash4_tab.fill(HASH_EMPTY);
            self.hash_base = self.base_offset;
        }
    }

    #[inline(always)]
    unsafe fn find_match_impl<const COLLECT_ALL: bool, F, M: MatchLen>(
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
        self.ensure_hash_range(abs_pos);
        let rel_i16 = (abs_pos - self.hash_base) as i16;
        let rel_i32 = rel_i16 as i32;
        let min_valid_abs = self
            .base_offset
            .max(abs_pos.saturating_sub(DEFLATE_MAX_MATCH_OFFSET));
        let min_valid_i32 = (min_valid_abs as isize - self.hash_base as isize) as i32;
        let src = data.as_ptr().add(pos);

        if pos + 4 > data.len() {
            let v3 = (src.read() as u32)
                | ((src.add(1).read() as u32) << 8)
                | ((src.add(2).read() as u32) << 16);
            let h3 = (v3.wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
            let cur3 = *self.hash3_tab.get_unchecked(h3) as i32;
            *self.hash3_tab.get_unchecked_mut(h3) = rel_i16;
            if cur3 >= min_valid_i32 && cur3 < rel_i32 {
                let p_abs = self.hash_base.wrapping_add_signed(cur3 as isize);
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

        let cur3 = *self.hash3_tab.get_unchecked(h3) as i32;
        *self.hash3_tab.get_unchecked_mut(h3) = rel_i16;

        let cur4 = *self.hash4_tab.get_unchecked(h4) as i32;
        *self.hash4_tab.get_unchecked_mut(h4) = rel_i16;

        let prev_val = if cur4 >= min_valid_i32 && cur4 < rel_i32 {
            let p_abs = self.hash_base.wrapping_add_signed(cur4 as isize);
            (abs_pos - p_abs) as u16
        } else {
            0
        };
        *self
            .prev_tab
            .get_unchecked_mut(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) = prev_val;

        let mut best_len = 0usize;
        let mut best_offset = 0usize;

        if COLLECT_ALL && cur3 >= min_valid_i32 && cur3 < rel_i32 {
            let p_abs = self.hash_base.wrapping_add_signed(cur3 as isize);
            let p_rel = p_abs - self.base_offset;
            let match_ptr = data.as_ptr().add(p_rel);
            let m3 = u32::from_le((match_ptr as *const u32).read_unaligned()) & 0xFFFFFF;
            if m3 == v3 {
                best_len = 3;
                best_offset = abs_pos - p_abs;
                on_match(3, best_offset);
            }
        }

        if cur4 >= min_valid_i32 && cur4 < rel_i32 && max_depth > 0 {
            let mut cur_abs = self.hash_base.wrapping_add_signed(cur4 as isize);
            let mut depth = 0usize;
            let mut depth_limit = max_depth;
            let max_len = min(DEFLATE_MAX_MATCH_LEN, data.len() - pos);
            let stop_len = min(nice_len, max_len);
            let good_len = (nice_len >> 1).max(16);
            let data_ptr = data.as_ptr();
            let prev_base = self.prev_tab.as_ptr();
            let mut best_tail_4 = 0u32;

            while cur_abs >= min_valid_abs && depth < depth_limit {
                let offset = abs_pos - cur_abs;
                let match_ptr = data_ptr.add(cur_abs - self.base_offset);

                if best_len < 4 {
                    if (match_ptr as *const u32).read_unaligned() == src_val_4 {
                        let len = match_len_fast::<M>(match_ptr, src, max_len, 4);
                        best_len = len;
                        best_offset = offset;
                        on_match(len, offset);
                        if len >= stop_len {
                            break;
                        }
                        if !COLLECT_ALL && len >= good_len && depth_limit > depth + 4 {
                            depth_limit = depth + ((depth_limit - depth) >> 2).max(4);
                        }
                        best_tail_4 = (src.add(best_len - 3) as *const u32).read_unaligned();
                    }
                } else if (match_ptr.add(best_len - 3) as *const u32).read_unaligned()
                    == best_tail_4
                    && (match_ptr as *const u32).read_unaligned() == src_val_4
                {
                    let len = match_len_fast::<M>(match_ptr, src, max_len, 4);
                    if len > best_len {
                        best_len = len;
                        best_offset = offset;
                        on_match(len, offset);
                        if len >= stop_len {
                            break;
                        }
                        if !COLLECT_ALL && len >= good_len && depth_limit > depth + 4 {
                            depth_limit = depth + ((depth_limit - depth) >> 2).max(4);
                        }
                        best_tail_4 = (src.add(best_len - 3) as *const u32).read_unaligned();
                    }
                }

                // Do not read the ring slot just overwritten by `abs_pos` when offset == 32768.
                if offset == DEFLATE_MAX_MATCH_OFFSET {
                    break;
                }
                let prev_offset_val = *prev_base.add(cur_abs & (MATCHFINDER_WINDOW_SIZE - 1));
                if prev_offset_val == 0 || (prev_offset_val as usize) > cur_abs {
                    break;
                }
                cur_abs -= prev_offset_val as usize;
                depth += 1;
            }
        }

        // For greedy find_match, defer the random cur3 read until hash4 fails to find any >= 4 match.
        if !COLLECT_ALL && best_len == 0 && cur3 >= min_valid_i32 && cur3 < rel_i32 {
            let p_abs = self.hash_base.wrapping_add_signed(cur3 as isize);
            let p_rel = p_abs - self.base_offset;
            let match_ptr = data.as_ptr().add(p_rel);
            let m3 = u32::from_le((match_ptr as *const u32).read_unaligned()) & 0xFFFFFF;
            if m3 == v3 {
                best_len = 3;
                best_offset = abs_pos - p_abs;
            }
        }

        (best_len, best_offset)
    }

    pub fn find_matches_packed(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
        out: &mut Vec<u32>,
    ) -> (usize, usize) {
        let mut on_match = |len: usize, offset: usize| {
            if len >= 3 {
                out.push((len as u32) | ((offset as u32) << 16));
            }
        };
        dispatch_match_len!(self.match_len, M => unsafe {
            self.find_match_impl::<true, _, M>(data, pos, max_depth, nice_len, &mut on_match)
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
            self.find_match_impl::<false, _, M>(data, pos, max_depth, nice_len, &mut on_match)
        })
    }

    pub fn skip_match(&mut self, data: &[u8], pos: usize) {
        if pos.checked_add(3).is_none_or(|end| end > data.len()) {
            return;
        }
        unsafe {
            let src = data.as_ptr().add(pos);
            let abs_pos = self.base_offset + pos;
            self.ensure_hash_range(abs_pos);
            let rel_i16 = (abs_pos - self.hash_base) as i16;
            let rel_i32 = rel_i16 as i32;
            if pos + 4 <= data.len() {
                let v4_le = u32::from_le((src as *const u32).read_unaligned());
                let h3 = ((v4_le & 0xFFFFFF).wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
                let h4 = (v4_le.wrapping_mul(HASH_MULT) >> (32 - HASH4_ORDER)) as usize;
                *self.hash3_tab.get_unchecked_mut(h3) = rel_i16;
                let cur4 = *self.hash4_tab.get_unchecked(h4) as i32;
                *self.hash4_tab.get_unchecked_mut(h4) = rel_i16;
                let min_valid_i32 = (self
                    .base_offset
                    .max(abs_pos.saturating_sub(DEFLATE_MAX_MATCH_OFFSET))
                    as isize
                    - self.hash_base as isize) as i32;
                let val = if cur4 >= min_valid_i32 && cur4 < rel_i32 {
                    let p_abs = self.hash_base.wrapping_add_signed(cur4 as isize);
                    (abs_pos - p_abs) as u16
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
                *self.hash3_tab.get_unchecked_mut(h3) = rel_i16;
            }
        }
    }

    pub fn skip_positions(&mut self, data: &[u8], pos: usize, count: usize) {
        if count == 0 {
            return;
        }

        let end_limit = data.len().saturating_sub(4);
        let batch_count = if data.len() >= 4 && pos <= end_limit {
            min(count, end_limit + 1 - pos)
        } else {
            0
        };

        unsafe {
            let mut done = 0usize;
            while done < batch_count {
                let abs_start = self.base_offset + pos + done;
                self.ensure_hash_range(abs_start);
                let room = (self.hash_base + HASH_SLIDE_STEP) - abs_start + 1;
                let chunk = min(batch_count - done, room);

                let mut ptr = data.as_ptr().add(pos + done);
                let end_ptr = ptr.add(chunk);
                let mut abs_pos = abs_start;
                let mut rel_i16 = (abs_start - self.hash_base) as i16;
                let hash_base = self.hash_base;
                let base_offset = self.base_offset;
                let win_threshold = base_offset + DEFLATE_MAX_MATCH_OFFSET;
                let mut min_valid_i32 = (base_offset
                    .max(abs_start.saturating_sub(DEFLATE_MAX_MATCH_OFFSET))
                    as isize
                    - hash_base as isize) as i32;
                let h3_base = self.hash3_tab.as_mut_ptr();
                let h4_base = self.hash4_tab.as_mut_ptr();
                let prev_base = self.prev_tab.as_mut_ptr();

                while ptr < end_ptr {
                    let v4_le = u32::from_le((ptr as *const u32).read_unaligned());
                    let h3 =
                        ((v4_le & 0xFFFFFF).wrapping_mul(HASH_MULT) >> (32 - HASH3_ORDER)) as usize;
                    let h4 = (v4_le.wrapping_mul(HASH_MULT) >> (32 - HASH4_ORDER)) as usize;

                    *h3_base.add(h3) = rel_i16;
                    let cur4 = *h4_base.add(h4) as i32;
                    *h4_base.add(h4) = rel_i16;

                    let val = if cur4 >= min_valid_i32 && cur4 < rel_i16 as i32 {
                        (rel_i16 as i32 - cur4) as u16
                    } else {
                        0
                    };
                    *prev_base.add(abs_pos & (MATCHFINDER_WINDOW_SIZE - 1)) = val;

                    ptr = ptr.add(1);
                    abs_pos += 1;
                    rel_i16 = rel_i16.wrapping_add(1);
                    if abs_pos > win_threshold {
                        min_valid_i32 += 1;
                    }
                }

                done += chunk;
            }
        }

        for i in batch_count..count {
            let Some(p) = pos.checked_add(i) else {
                break;
            };
            self.skip_match(data, p);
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
            mf.find_matches_packed(&data, DEFLATE_MAX_MATCH_OFFSET + 16, 64, 258, &mut matches);
        assert_eq!(len, 8);
        assert_eq!(off, DEFLATE_MAX_MATCH_OFFSET);
        let max_off = DEFLATE_MAX_MATCH_OFFSET as u32;
        assert_eq!(matches.last(), Some(&(8u32 | (max_off << 16))));

        mf.skip_positions(
            &data,
            DEFLATE_MAX_MATCH_OFFSET + 17,
            tail_pos - (DEFLATE_MAX_MATCH_OFFSET + 17),
        );
        let (tlen, toff) = mf.find_match(&data, tail_pos, 64, 258);
        assert_eq!((tlen, toff), (3, 10));
    }

    #[test]
    fn test_hash_chain_multiple_slides_and_large_advance() {
        let mut mf = MatchFinder::new();
        let mut rng = 0x5A5A_1234u32;
        let len = 110_000;
        let mut data: Vec<u8> = (0..len)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                rng as u8
            })
            .collect();

        // Place an exact 32768-byte match crossing multiple HASH_SLIDE_STEP (32767) slides.
        let p2 = 90_000;
        let p1 = p2 - DEFLATE_MAX_MATCH_OFFSET;
        data[p1..p1 + 12].copy_from_slice(b"SLIDE_TEST!!");
        data[p2..p2 + 12].copy_from_slice(b"SLIDE_TEST!!");
        data[p1 + 12] = b'A';
        data[p2 + 12] = b'B';

        // Also test a position just beyond the window (offset 32769) is rejected.
        let q2 = 70_000;
        let q1 = q2 - (DEFLATE_MAX_MATCH_OFFSET + 1);
        data[q1..q1 + 12].copy_from_slice(b"TOO_FAR_AWAY");
        data[q2..q2 + 12].copy_from_slice(b"TOO_FAR_AWAY");

        mf.prepare(data.len());
        mf.skip_positions(&data, 0, q2);
        let (far_len, far_off) = mf.find_match(&data, q2, 64, 258);
        assert!(far_off <= DEFLATE_MAX_MATCH_OFFSET, "far_len={far_len} far_off={far_off}");
        assert_ne!(far_len, 12);

        mf.skip_positions(&data, q2 + 1, p2 - (q2 + 1));
        let (mlen, moff) = mf.find_match(&data, p2, 64, 258);
        assert_eq!((mlen, moff), (12, DEFLATE_MAX_MATCH_OFFSET));

        // Advancing by > 2 * HASH_SLIDE_STEP must clear stale relative entries cleanly.
        mf.advance(100_000);
        mf.prepare(64);
        assert_eq!(mf.find_match(&data[..64], 0, 64, 258), (0, 0));
    }

    #[test]
    fn test_hash_chain_duplicate_pos_and_skip_overflow() {
        let mut mf = MatchFinder::new();
        let data = b"abcdefabcdefabcdef";
        mf.prepare(data.len());
        assert_eq!(mf.find_match(data, 6, 32, 258), (0, 0));
        // Re-querying the same or an earlier position must never return offset 0 or underflow.
        assert_eq!(mf.find_match(data, 6, 32, 258), (0, 0));
        assert_eq!(mf.find_match(data, 0, 32, 258), (0, 0));
        let mut matches = Vec::new();
        assert_eq!(mf.find_matches_packed(data, 6, 32, 258, &mut matches), (12, 6));
        assert_eq!(mf.find_matches_packed(data, 6, 32, 258, &mut matches), (0, 0));
        // Tail len-3 path at duplicate position.
        let tail = data.len() - 3;
        assert_eq!(mf.find_match(data, tail, 32, 258), (0, 0));
        assert_eq!(mf.find_match(data, tail, 32, 258), (0, 0));
        // skip_positions near usize::MAX must not overflow.
        mf.skip_positions(data, usize::MAX - 1, 8);
        mf.skip_positions(data, usize::MAX, 4);
    }
}
