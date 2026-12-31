#![allow(dead_code)]
#[cfg(target_arch = "x86_64")]
use std::cmp::min;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchLenStrategy {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx10,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    WasmSimd128,
}

pub(super) trait MatchLen {
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize;
}

/// Fast inline match-length check starting at offset `SKIP` (already verified equal).
/// Resolves short mismatches in ~2 cycles without entering a SIMD kernel.
#[inline(always)]
pub(super) unsafe fn match_len_fast<M: MatchLen>(
    a: *const u8,
    b: *const u8,
    max_len: usize,
    skip: usize,
) -> usize {
    let mut len = skip;
    if len + 8 <= max_len {
        let av = (a.add(len) as *const u64).read_unaligned();
        let bv = (b.add(len) as *const u64).read_unaligned();
        if av != bv {
            #[cfg(target_endian = "little")]
            return len + ((av ^ bv).trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            return len + ((av ^ bv).leading_zeros() >> 3) as usize;
        }
        len += 8;
        if len + 8 <= max_len {
            let av2 = (a.add(len) as *const u64).read_unaligned();
            let bv2 = (b.add(len) as *const u64).read_unaligned();
            if av2 != bv2 {
                #[cfg(target_endian = "little")]
                return len + ((av2 ^ bv2).trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                return len + ((av2 ^ bv2).leading_zeros() >> 3) as usize;
            }
            len += 8;
        } else {
            return len + match_len_sw(a.add(len), b.add(len), max_len - len);
        }
    } else {
        return len + match_len_sw(a.add(len), b.add(len), max_len - len);
    }
    len + M::calc(a.add(len), b.add(len), max_len - len)
}

pub(super) struct ScalarStrategy;
impl MatchLen for ScalarStrategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_sw(a, b, max_len)
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) struct Sse2Strategy;
#[cfg(target_arch = "x86_64")]
impl MatchLen for Sse2Strategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_sse2(a, b, max_len)
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) struct Avx2Strategy;
#[cfg(target_arch = "x86_64")]
impl MatchLen for Avx2Strategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_avx2(a, b, max_len)
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) struct Avx512Strategy;
#[cfg(target_arch = "x86_64")]
impl MatchLen for Avx512Strategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_avx512(a, b, max_len)
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) struct Avx10Strategy;
#[cfg(target_arch = "x86_64")]
impl MatchLen for Avx10Strategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_avx10(a, b, max_len)
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) struct NeonStrategy;
#[cfg(target_arch = "aarch64")]
impl MatchLen for NeonStrategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_neon(a, b, max_len)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) struct WasmSimd128Strategy;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl MatchLen for WasmSimd128Strategy {
    #[inline(always)]
    unsafe fn calc(a: *const u8, b: *const u8, max_len: usize) -> usize {
        match_len_wasm_simd128(a, b, max_len)
    }
}

#[inline(always)]
pub(super) unsafe fn match_len_sw(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 0;
    while len + 8 <= max_len {
        let a_val = (a.add(len) as *const u64).read_unaligned();
        let b_val = (b.add(len) as *const u64).read_unaligned();
        if a_val != b_val {
            #[cfg(target_endian = "little")]
            return len + ((a_val ^ b_val).trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            return len + ((a_val ^ b_val).leading_zeros() >> 3) as usize;
        }
        len += 8;
    }

    if len + 4 <= max_len {
        let a_val = (a.add(len) as *const u32).read_unaligned();
        let b_val = (b.add(len) as *const u32).read_unaligned();
        if a_val != b_val {
            #[cfg(target_endian = "little")]
            return len + ((a_val ^ b_val).trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            return len + ((a_val ^ b_val).leading_zeros() >> 3) as usize;
        }
        len += 4;
    }

    while len < max_len && *a.add(len) == *b.add(len) {
        len += 1;
    }
    len
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "sse2")]
pub(super) unsafe fn match_len_sse2(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 0;

    if len + 16 <= max_len {
        let v1 = _mm_loadu_si128(a as *const __m128i);
        let v2 = _mm_loadu_si128(b as *const __m128i);
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v1, v2)) as u32;
        if mask != 0xFFFF {
            return (!mask).trailing_zeros() as usize;
        }
        len += 16;
    }

    while len + 64 <= max_len {
        let cmp1 = _mm_cmpeq_epi8(
            _mm_loadu_si128(a.add(len) as *const __m128i),
            _mm_loadu_si128(b.add(len) as *const __m128i),
        );
        let cmp2 = _mm_cmpeq_epi8(
            _mm_loadu_si128(a.add(len + 16) as *const __m128i),
            _mm_loadu_si128(b.add(len + 16) as *const __m128i),
        );
        let cmp3 = _mm_cmpeq_epi8(
            _mm_loadu_si128(a.add(len + 32) as *const __m128i),
            _mm_loadu_si128(b.add(len + 32) as *const __m128i),
        );
        let cmp4 = _mm_cmpeq_epi8(
            _mm_loadu_si128(a.add(len + 48) as *const __m128i),
            _mm_loadu_si128(b.add(len + 48) as *const __m128i),
        );

        let cmp_all = _mm_and_si128(_mm_and_si128(cmp1, cmp2), _mm_and_si128(cmp3, cmp4));
        if _mm_movemask_epi8(cmp_all) as u32 != 0xFFFF {
            let mask1 = _mm_movemask_epi8(cmp1) as u32;
            if mask1 != 0xFFFF {
                return len + (!mask1).trailing_zeros() as usize;
            }
            let mask2 = _mm_movemask_epi8(cmp2) as u32;
            if mask2 != 0xFFFF {
                return len + 16 + (!mask2).trailing_zeros() as usize;
            }
            let mask3 = _mm_movemask_epi8(cmp3) as u32;
            if mask3 != 0xFFFF {
                return len + 32 + (!mask3).trailing_zeros() as usize;
            }
            let mask4 = _mm_movemask_epi8(cmp4) as u32;
            return len + 48 + (!mask4).trailing_zeros() as usize;
        }
        len += 64;
    }

    while len + 16 <= max_len {
        let cmp = _mm_cmpeq_epi8(
            _mm_loadu_si128(a.add(len) as *const __m128i),
            _mm_loadu_si128(b.add(len) as *const __m128i),
        );
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0xFFFF {
            return len + (!mask).trailing_zeros() as usize;
        }
        len += 16;
    }

    if len < max_len {
        if max_len >= 16 {
            let cmp = _mm_cmpeq_epi8(
                _mm_loadu_si128(a.add(max_len - 16) as *const __m128i),
                _mm_loadu_si128(b.add(max_len - 16) as *const __m128i),
            );
            let mask = _mm_movemask_epi8(cmp) as u32;
            if mask != 0xFFFF {
                return max_len - 16 + (!mask).trailing_zeros() as usize;
            }
            return max_len;
        }
        return len + match_len_sw(a.add(len), b.add(len), max_len - len);
    }
    len
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn match_len_avx2(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len;

    if max_len >= 32 {
        let cmp = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a as *const __m256i),
            _mm256_loadu_si256(b as *const __m256i),
        );
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0xFFFFFFFF {
            return (!mask).trailing_zeros() as usize;
        }
        len = 32;
    } else {
        return match_len_sw(a, b, max_len);
    }

    // DEFLATE matches are capped at 258 bytes, so a 128-byte loop covers the full range
    // (a 256-byte loop after the initial 32-byte check could never execute).
    while len + 128 <= max_len {
        let cmp1 = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(len) as *const __m256i),
            _mm256_loadu_si256(b.add(len) as *const __m256i),
        );
        let cmp2 = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(len + 32) as *const __m256i),
            _mm256_loadu_si256(b.add(len + 32) as *const __m256i),
        );
        let cmp3 = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(len + 64) as *const __m256i),
            _mm256_loadu_si256(b.add(len + 64) as *const __m256i),
        );
        let cmp4 = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(len + 96) as *const __m256i),
            _mm256_loadu_si256(b.add(len + 96) as *const __m256i),
        );

        let and_all = _mm256_and_si256(_mm256_and_si256(cmp1, cmp2), _mm256_and_si256(cmp3, cmp4));
        if _mm256_movemask_epi8(and_all) as u32 == 0xFFFFFFFF {
            len += 128;
            continue;
        }

        let mask1 = _mm256_movemask_epi8(cmp1) as u32;
        if mask1 != 0xFFFFFFFF {
            return len + (!mask1).trailing_zeros() as usize;
        }
        let mask2 = _mm256_movemask_epi8(cmp2) as u32;
        if mask2 != 0xFFFFFFFF {
            return len + 32 + (!mask2).trailing_zeros() as usize;
        }
        let mask3 = _mm256_movemask_epi8(cmp3) as u32;
        if mask3 != 0xFFFFFFFF {
            return len + 64 + (!mask3).trailing_zeros() as usize;
        }
        let mask4 = _mm256_movemask_epi8(cmp4) as u32;
        return len + 96 + (!mask4).trailing_zeros() as usize;
    }

    while len + 32 <= max_len {
        let cmp = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(len) as *const __m256i),
            _mm256_loadu_si256(b.add(len) as *const __m256i),
        );
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0xFFFFFFFF {
            return len + (!mask).trailing_zeros() as usize;
        }
        len += 32;
    }

    if len < max_len {
        let cmp = _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(max_len - 32) as *const __m256i),
            _mm256_loadu_si256(b.add(max_len - 32) as *const __m256i),
        );
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0xFFFFFFFF {
            return max_len - 32 + (!mask).trailing_zeros() as usize;
        }
        return max_len;
    }
    len
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512bw,avx2")]
pub(super) unsafe fn match_len_avx512(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 0;

    if max_len >= 64 {
        let mask = _mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512(a as *const _),
            _mm512_loadu_si512(b as *const _),
        );
        if mask != u64::MAX {
            return (!mask).trailing_zeros() as usize;
        }
        len = 64;
    }

    while len + 128 <= max_len {
        let mask1 = _mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512(a.add(len) as *const _),
            _mm512_loadu_si512(b.add(len) as *const _),
        );
        let mask2 = _mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512(a.add(len + 64) as *const _),
            _mm512_loadu_si512(b.add(len + 64) as *const _),
        );
        if (mask1 & mask2) == u64::MAX {
            len += 128;
            continue;
        }
        if mask1 != u64::MAX {
            return len + (!mask1).trailing_zeros() as usize;
        }
        return len + 64 + (!mask2).trailing_zeros() as usize;
    }

    while len + 64 <= max_len {
        let mask = _mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512(a.add(len) as *const _),
            _mm512_loadu_si512(b.add(len) as *const _),
        );
        if mask != u64::MAX {
            return len + (!mask).trailing_zeros() as usize;
        }
        len += 64;
    }
    len + match_len_avx2(a.add(len), b.add(len), max_len - len)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512vl,avx512bw")]
pub(super) unsafe fn match_len_avx10(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 0;

    if max_len >= 32 {
        let mask = _mm256_cmpeq_epi8_mask(
            _mm256_loadu_si256(a as *const _),
            _mm256_loadu_si256(b as *const _),
        );
        if mask != 0xFFFFFFFF {
            return (!mask).trailing_zeros() as usize;
        }
        len = 32;
    }

    while len + 128 <= max_len {
        let mask1 = _mm256_cmpeq_epi8_mask(
            _mm256_loadu_si256(a.add(len) as *const _),
            _mm256_loadu_si256(b.add(len) as *const _),
        );
        let mask2 = _mm256_cmpeq_epi8_mask(
            _mm256_loadu_si256(a.add(len + 32) as *const _),
            _mm256_loadu_si256(b.add(len + 32) as *const _),
        );
        let mask3 = _mm256_cmpeq_epi8_mask(
            _mm256_loadu_si256(a.add(len + 64) as *const _),
            _mm256_loadu_si256(b.add(len + 64) as *const _),
        );
        let mask4 = _mm256_cmpeq_epi8_mask(
            _mm256_loadu_si256(a.add(len + 96) as *const _),
            _mm256_loadu_si256(b.add(len + 96) as *const _),
        );

        if (mask1 & mask2 & mask3 & mask4) == 0xFFFFFFFF {
            len += 128;
            continue;
        }
        if (mask1 & mask2) != 0xFFFFFFFF {
            if mask1 != 0xFFFFFFFF {
                return len + (!mask1).trailing_zeros() as usize;
            }
            return len + 32 + (!mask2).trailing_zeros() as usize;
        }
        if mask3 != 0xFFFFFFFF {
            return len + 64 + (!mask3).trailing_zeros() as usize;
        }
        return len + 96 + (!mask4).trailing_zeros() as usize;
    }

    while len + 32 <= max_len {
        let mask = _mm256_cmpeq_epi8_mask(
            _mm256_loadu_si256(a.add(len) as *const _),
            _mm256_loadu_si256(b.add(len) as *const _),
        );
        if mask != 0xFFFFFFFF {
            return len + (!mask).trailing_zeros() as usize;
        }
        len += 32;
    }

    let rem = max_len - len;
    if rem > 0 {
        let k = (1u32 << rem).wrapping_sub(1);
        let v1 = _mm256_maskz_loadu_epi8(k, a.add(len) as *const _);
        let v2 = _mm256_maskz_loadu_epi8(k, b.add(len) as *const _);
        let mask = _mm256_cmpeq_epi8_mask(v1, v2);
        len += min(rem, (!mask).trailing_zeros() as usize);
    }
    len
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn match_len_neon(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 0;

    while len + 64 <= max_len {
        let xor0 = veorq_u8(vld1q_u8(a.add(len)), vld1q_u8(b.add(len)));
        let xor1 = veorq_u8(vld1q_u8(a.add(len + 16)), vld1q_u8(b.add(len + 16)));
        let xor2 = veorq_u8(vld1q_u8(a.add(len + 32)), vld1q_u8(b.add(len + 32)));
        let xor3 = veorq_u8(vld1q_u8(a.add(len + 48)), vld1q_u8(b.add(len + 48)));
        let c64 = vreinterpretq_u64_u8(vorrq_u8(vorrq_u8(xor0, xor1), vorrq_u8(xor2, xor3)));
        if (vgetq_lane_u64::<0>(c64) | vgetq_lane_u64::<1>(c64)) == 0 {
            len += 64;
            continue;
        }
        for (off, xvec) in [(0usize, xor0), (16, xor1), (32, xor2), (48, xor3)] {
            let x = vreinterpretq_u64_u8(xvec);
            let lo = vgetq_lane_u64::<0>(x);
            if lo != 0 {
                return len + off + (lo.to_le().trailing_zeros() as usize >> 3);
            }
            let hi = vgetq_lane_u64::<1>(x);
            if hi != 0 {
                return len + off + 8 + (hi.to_le().trailing_zeros() as usize >> 3);
            }
        }
    }

    while len + 32 <= max_len {
        let xor0 = veorq_u8(vld1q_u8(a.add(len)), vld1q_u8(b.add(len)));
        let xor1 = veorq_u8(vld1q_u8(a.add(len + 16)), vld1q_u8(b.add(len + 16)));
        let c64 = vreinterpretq_u64_u8(vorrq_u8(xor0, xor1));

        if (vgetq_lane_u64::<0>(c64) | vgetq_lane_u64::<1>(c64)) == 0 {
            len += 32;
            continue;
        }
        let x0 = vreinterpretq_u64_u8(xor0);
        let lo0 = vgetq_lane_u64::<0>(x0);
        if lo0 != 0 {
            return len + (lo0.to_le().trailing_zeros() as usize >> 3);
        }
        let hi0 = vgetq_lane_u64::<1>(x0);
        if hi0 != 0 {
            return len + 8 + (hi0.to_le().trailing_zeros() as usize >> 3);
        }
        let x1 = vreinterpretq_u64_u8(xor1);
        let lo1 = vgetq_lane_u64::<0>(x1);
        if lo1 != 0 {
            return len + 16 + (lo1.to_le().trailing_zeros() as usize >> 3);
        }
        let hi1 = vgetq_lane_u64::<1>(x1);
        return len + 24 + (hi1.to_le().trailing_zeros() as usize >> 3);
    }

    if len + 16 <= max_len {
        let xor = vreinterpretq_u64_u8(veorq_u8(vld1q_u8(a.add(len)), vld1q_u8(b.add(len))));
        let low = vgetq_lane_u64::<0>(xor);
        if low != 0 {
            return len + (low.to_le().trailing_zeros() as usize >> 3);
        }
        let high = vgetq_lane_u64::<1>(xor);
        if high != 0 {
            return len + 8 + (high.to_le().trailing_zeros() as usize >> 3);
        }
        len += 16;
    }

    len + match_len_sw(a.add(len), b.add(len), max_len - len)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub(super) unsafe fn match_len_wasm_simd128(a: *const u8, b: *const u8, max_len: usize) -> usize {
    use core::arch::wasm32::*;
    let mut len = 0;

    while len + 32 <= max_len {
        let cmp0 = u8x16_eq(
            v128_load(a.add(len) as *const v128),
            v128_load(b.add(len) as *const v128),
        );
        let cmp1 = u8x16_eq(
            v128_load(a.add(len + 16) as *const v128),
            v128_load(b.add(len + 16) as *const v128),
        );
        let both = v128_and(cmp0, cmp1);
        if u8x16_bitmask(both) == 0xFFFF {
            len += 32;
            continue;
        }
        let m0 = u8x16_bitmask(cmp0);
        if m0 != 0xFFFF {
            return len + (!m0 as u16).trailing_zeros() as usize;
        }
        let m1 = u8x16_bitmask(cmp1);
        return len + 16 + (!m1 as u16).trailing_zeros() as usize;
    }

    if len + 16 <= max_len {
        let cmp = u8x16_eq(
            v128_load(a.add(len) as *const v128),
            v128_load(b.add(len) as *const v128),
        );
        let m = u8x16_bitmask(cmp);
        if m != 0xFFFF {
            return len + (!m as u16).trailing_zeros() as usize;
        }
        len += 16;
    }

    len + match_len_sw(a.add(len), b.add(len), max_len - len)
}

pub(super) fn get_match_len_strategy() -> MatchLenStrategy {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx2")
        {
            return MatchLenStrategy::Avx10;
        }
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx2") {
            return MatchLenStrategy::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return MatchLenStrategy::Avx2;
        }
        if is_x86_feature_detected!("sse2") {
            return MatchLenStrategy::Sse2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return MatchLenStrategy::Neon;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return MatchLenStrategy::WasmSimd128;
    }
    #[allow(unreachable_code)]
    MatchLenStrategy::Scalar
}
