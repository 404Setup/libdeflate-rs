#![allow(dead_code)]
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{BLOCK_SIZE, hsum_epi32_sse2};
use crate::adler32::reduce_mod_65521;

#[inline(never)]
#[target_feature(enable = "sse2")]
pub unsafe fn adler32_x86_sse2(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut data = p;

    let mults_a = _mm_set_epi16(25, 26, 27, 28, 29, 30, 31, 32);
    let mults_b = _mm_set_epi16(17, 18, 19, 20, 21, 22, 23, 24);
    let mults_c = _mm_set_epi16(9, 10, 11, 12, 13, 14, 15, 16);
    let mults_d = _mm_set_epi16(1, 2, 3, 4, 5, 6, 7, 8);
    let v_zero = _mm_setzero_si128();

    while data.len() >= 32 {
        let n = std::cmp::min(data.len(), BLOCK_SIZE) & !31;

        s2 = reduce_mod_65521(s2 + s1 * n as u32);

        let mut v_s1 = _mm_setzero_si128();
        let mut v_s1_sums = _mm_setzero_si128();
        let mut v_byte_sums_a = _mm_setzero_si128();
        let mut v_byte_sums_b = _mm_setzero_si128();
        let mut v_byte_sums_c = _mm_setzero_si128();
        let mut v_byte_sums_d = _mm_setzero_si128();

        let mut chunk_n = n;

        while chunk_n >= 128 {
            let data_a_1 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let data_b_1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
            let data_a_2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
            let data_b_2 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);
            let data_a_3 = _mm_loadu_si128(data.as_ptr().add(64) as *const __m128i);
            let data_b_3 = _mm_loadu_si128(data.as_ptr().add(80) as *const __m128i);
            let data_a_4 = _mm_loadu_si128(data.as_ptr().add(96) as *const __m128i);
            let data_b_4 = _mm_loadu_si128(data.as_ptr().add(112) as *const __m128i);

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a_1, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a_1, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b_1, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b_1, v_zero));

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a_2, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a_2, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b_2, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b_2, v_zero));

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a_3, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a_3, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b_3, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b_3, v_zero));

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a_4, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a_4, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b_4, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b_4, v_zero));

            let sad_1 = _mm_add_epi32(
                _mm_sad_epu8(data_a_1, v_zero),
                _mm_sad_epu8(data_b_1, v_zero),
            );
            let sad_2 = _mm_add_epi32(
                _mm_sad_epu8(data_a_2, v_zero),
                _mm_sad_epu8(data_b_2, v_zero),
            );
            let sad_3 = _mm_add_epi32(
                _mm_sad_epu8(data_a_3, v_zero),
                _mm_sad_epu8(data_b_3, v_zero),
            );
            let sad_4 = _mm_add_epi32(
                _mm_sad_epu8(data_a_4, v_zero),
                _mm_sad_epu8(data_b_4, v_zero),
            );

            let s1_x4 = _mm_slli_epi32(v_s1, 2);
            let inc_1 = _mm_add_epi32(
                _mm_add_epi32(sad_1, _mm_add_epi32(sad_1, sad_1)),
                _mm_add_epi32(_mm_add_epi32(sad_2, sad_2), sad_3),
            );
            v_s1_sums = _mm_add_epi32(v_s1_sums, _mm_add_epi32(s1_x4, inc_1));

            let total_sad = _mm_add_epi32(_mm_add_epi32(sad_1, sad_2), _mm_add_epi32(sad_3, sad_4));
            v_s1 = _mm_add_epi32(v_s1, total_sad);

            data = &data[128..];
            chunk_n -= 128;
        }

        while chunk_n >= 64 {
            let data_a_1 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let data_b_1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
            let data_a_2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
            let data_b_2 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);

            let sad_1 = _mm_add_epi32(
                _mm_sad_epu8(data_a_1, v_zero),
                _mm_sad_epu8(data_b_1, v_zero),
            );
            let sad_2 = _mm_add_epi32(
                _mm_sad_epu8(data_a_2, v_zero),
                _mm_sad_epu8(data_b_2, v_zero),
            );

            let v_s1_sh = _mm_add_epi32(v_s1, v_s1);
            v_s1_sums = _mm_add_epi32(v_s1_sums, _mm_add_epi32(v_s1_sh, sad_1));
            v_s1 = _mm_add_epi32(v_s1, _mm_add_epi32(sad_1, sad_2));

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a_1, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a_1, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b_1, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b_1, v_zero));

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a_2, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a_2, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b_2, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b_2, v_zero));

            data = &data[64..];
            chunk_n -= 64;
        }

        while chunk_n >= 32 {
            let data_a = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let data_b = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);

            v_s1_sums = _mm_add_epi32(v_s1_sums, v_s1);

            v_byte_sums_a = _mm_add_epi16(v_byte_sums_a, _mm_unpacklo_epi8(data_a, v_zero));
            v_byte_sums_b = _mm_add_epi16(v_byte_sums_b, _mm_unpackhi_epi8(data_a, v_zero));
            v_byte_sums_c = _mm_add_epi16(v_byte_sums_c, _mm_unpacklo_epi8(data_b, v_zero));
            v_byte_sums_d = _mm_add_epi16(v_byte_sums_d, _mm_unpackhi_epi8(data_b, v_zero));

            v_s1 = _mm_add_epi32(
                v_s1,
                _mm_add_epi32(_mm_sad_epu8(data_a, v_zero), _mm_sad_epu8(data_b, v_zero)),
            );

            data = &data[32..];
            chunk_n -= 32;
        }

        let mut v_s2 = _mm_add_epi32(
            _mm_madd_epi16(v_byte_sums_a, mults_a),
            _mm_madd_epi16(v_byte_sums_b, mults_b),
        );
        v_s2 = _mm_add_epi32(
            v_s2,
            _mm_add_epi32(
                _mm_madd_epi16(v_byte_sums_c, mults_c),
                _mm_madd_epi16(v_byte_sums_d, mults_d),
            ),
        );

        v_s2 = _mm_add_epi32(v_s2, _mm_slli_epi32(v_s1_sums, 5));

        s1 = reduce_mod_65521(s1 + hsum_epi32_sse2(v_s1));
        s2 = reduce_mod_65521(s2 + hsum_epi32_sse2(v_s2));
    }

    if data.len() >= 16 {
        let d = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let sad = _mm_sad_epu8(d, v_zero);
        let sum_s1 = hsum_epi32_sse2(sad);
        s2 = reduce_mod_65521(s2 + s1 * 16);
        s1 += sum_s1;

        let d_lo = _mm_unpacklo_epi8(d, v_zero);
        let d_hi = _mm_unpackhi_epi8(d, v_zero);
        let w_lo = _mm_set_epi16(9, 10, 11, 12, 13, 14, 15, 16);
        let w_hi = _mm_set_epi16(1, 2, 3, 4, 5, 6, 7, 8);
        let s = _mm_add_epi32(_mm_madd_epi16(d_lo, w_lo), _mm_madd_epi16(d_hi, w_hi));
        s2 = reduce_mod_65521(s2 + hsum_epi32_sse2(s));

        data = &data[16..];
    }

    let mut ptr = data.as_ptr();
    let mut len = data.len();
    adler32_tail!(s1, s2, ptr, len);

    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
