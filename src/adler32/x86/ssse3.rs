#![allow(dead_code)]
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{BLOCK_SIZE, hsum_epi32_sse2};
use crate::adler32::reduce_mod_65521;

/// SSSE3 Adler-32 using `pmaddubsw` with `[8..1, 8..1]` weights so up to 8 vectors
/// accumulate in signed `i16` (`8 * 255 * 15 = 30600 <= 32767`) per `pmaddwd`.
/// The missing `+8 * sum(bytes 0..8)` per 16-byte chunk is added once per block via `v_s1`.
#[inline(never)]
#[target_feature(enable = "ssse3")]
pub unsafe fn adler32_x86_ssse3(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut ptr = p.as_ptr();
    let mut len = p.len();

    if len >= 16 {
        let weights = _mm_set_epi8(1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8);
        let ones_i16 = _mm_set1_epi16(1);
        let v_zero = _mm_setzero_si128();

        while len >= 16 {
            let n = std::cmp::min(len, BLOCK_SIZE) & !15;
            s2 = reduce_mod_65521(s2 + s1 * n as u32);

            let mut v_s1 = _mm_setzero_si128();
            let mut v_s1_sums = _mm_setzero_si128();
            let mut v_s2 = _mm_setzero_si128();
            let mut chunk_n = n;

            while chunk_n >= 128 {
                let d0 = _mm_loadu_si128(ptr as *const __m128i);
                let d1 = _mm_loadu_si128(ptr.add(16) as *const __m128i);
                let d2 = _mm_loadu_si128(ptr.add(32) as *const __m128i);
                let d3 = _mm_loadu_si128(ptr.add(48) as *const __m128i);
                let d4 = _mm_loadu_si128(ptr.add(64) as *const __m128i);
                let d5 = _mm_loadu_si128(ptr.add(80) as *const __m128i);
                let d6 = _mm_loadu_si128(ptr.add(96) as *const __m128i);
                let d7 = _mm_loadu_si128(ptr.add(112) as *const __m128i);

                let m01 = _mm_add_epi16(
                    _mm_maddubs_epi16(d0, weights),
                    _mm_maddubs_epi16(d1, weights),
                );
                let m23 = _mm_add_epi16(
                    _mm_maddubs_epi16(d2, weights),
                    _mm_maddubs_epi16(d3, weights),
                );
                let m45 = _mm_add_epi16(
                    _mm_maddubs_epi16(d4, weights),
                    _mm_maddubs_epi16(d5, weights),
                );
                let m67 = _mm_add_epi16(
                    _mm_maddubs_epi16(d6, weights),
                    _mm_maddubs_epi16(d7, weights),
                );
                let m_all = _mm_add_epi16(_mm_add_epi16(m01, m23), _mm_add_epi16(m45, m67));
                v_s2 = _mm_add_epi32(v_s2, _mm_madd_epi16(m_all, ones_i16));

                let s0 = _mm_sad_epu8(d0, v_zero);
                let s1v = _mm_sad_epu8(d1, v_zero);
                let s2v = _mm_sad_epu8(d2, v_zero);
                let s3 = _mm_sad_epu8(d3, v_zero);
                let s4 = _mm_sad_epu8(d4, v_zero);
                let s5 = _mm_sad_epu8(d5, v_zero);
                let s6 = _mm_sad_epu8(d6, v_zero);
                let s7 = _mm_sad_epu8(d7, v_zero);

                // Weighted prefix sum for 8 consecutive 16-byte chunks:
                // 8*v_s1 + 7*s0 + 6*s1 + 5*s2 + 4*s3 + 3*s4 + 2*s5 + s6.
                let t01 = _mm_add_epi32(s0, s1v);
                let t23 = _mm_add_epi32(s2v, s3);
                let t45 = _mm_add_epi32(s4, s5);
                let t67 = _mm_add_epi32(s6, s7);
                let t03 = _mm_add_epi32(t01, t23);
                let t47 = _mm_add_epi32(t45, t67);

                let inc_hi = _mm_add_epi32(_mm_slli_epi32(t03, 2), _mm_add_epi32(t01, t01));
                let inc_lo = _mm_add_epi32(
                    _mm_add_epi32(s0, s2v),
                    _mm_add_epi32(_mm_add_epi32(t45, t45), _mm_add_epi32(s4, s6)),
                );
                v_s1_sums = _mm_add_epi32(
                    v_s1_sums,
                    _mm_add_epi32(_mm_slli_epi32(v_s1, 3), _mm_add_epi32(inc_hi, inc_lo)),
                );
                v_s1 = _mm_add_epi32(v_s1, _mm_add_epi32(t03, t47));

                ptr = ptr.add(128);
                chunk_n -= 128;
                len -= 128;
            }

            let mut m_rem = _mm_setzero_si128();
            while chunk_n >= 16 {
                let d = _mm_loadu_si128(ptr as *const __m128i);
                v_s1_sums = _mm_add_epi32(v_s1_sums, v_s1);
                v_s1 = _mm_add_epi32(v_s1, _mm_sad_epu8(d, v_zero));
                m_rem = _mm_add_epi16(m_rem, _mm_maddubs_epi16(d, weights));
                ptr = ptr.add(16);
                chunk_n -= 16;
                len -= 16;
            }
            v_s2 = _mm_add_epi32(v_s2, _mm_madd_epi16(m_rem, ones_i16));
            v_s2 = _mm_add_epi32(v_s2, _mm_slli_epi32(v_s1_sums, 4));

            let s1_lo = _mm_cvtsi128_si32(v_s1) as u32;
            let s1_hi = _mm_cvtsi128_si32(_mm_srli_si128(v_s1, 8)) as u32;
            s1 = reduce_mod_65521(s1 + s1_lo + s1_hi);
            s2 = reduce_mod_65521(s2 + hsum_epi32_sse2(v_s2) + (s1_lo << 3));
        }
    }

    adler32_tail!(s1, s2, ptr, len);
    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
