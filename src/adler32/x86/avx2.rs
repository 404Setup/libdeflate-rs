#![allow(dead_code)]
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{AVX_BLOCK_SIZE, hsum_epi32_avx2, hsum_epi32_sse2};
use crate::adler32::reduce_mod_65521;

#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn adler32_x86_avx2(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;

    let mut ptr = p.as_ptr();
    let mut len = p.len();

    if len > 2048 {
        let align = (ptr as usize) & 31;
        if align != 0 {
            let original_len_p = std::cmp::min(len, 32 - align);
            let mut len_p = original_len_p;
            while len_p >= 8 {
                adler32_chunk8!(s1, s2, ptr, len_p);
            }
            adler32_tail!(s1, s2, ptr, len_p);
            s1 = reduce_mod_65521(s1);
            s2 = reduce_mod_65521(s2);
            len -= original_len_p;
        }
    }

    let weights = _mm256_set_epi8(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    );
    let ones_i16 = _mm256_set1_epi16(1);
    let v_zero = _mm256_setzero_si256();

    while len >= 32 {
        let n_rounded = std::cmp::min(len, AVX_BLOCK_SIZE) & !31;
        s2 = reduce_mod_65521(s2 + s1 * n_rounded as u32);

        let mut v_s1 = _mm256_setzero_si256();
        let mut v_s1_acc = _mm256_setzero_si256();
        let mut v_inc_acc_a = _mm256_setzero_si256();

        let mut chunk_n = n_rounded;

        let mut v_s2_a = _mm256_setzero_si256();
        let mut v_s2_b = _mm256_setzero_si256();
        let mut v_s2_c = _mm256_setzero_si256();
        let mut v_s2_d = _mm256_setzero_si256();

        if chunk_n >= 256 {
            let mut v_s2_e = _mm256_setzero_si256();
            let mut v_s2_f = _mm256_setzero_si256();
            let mut v_s2_g = _mm256_setzero_si256();
            let mut v_s2_h = _mm256_setzero_si256();

            while chunk_n >= 256 {
                let data_a_1 = _mm256_loadu_si256(ptr as *const __m256i);
                let data_b_1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                let data_a_2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                let data_b_2 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);

                let sad1 = _mm256_sad_epu8(data_a_1, v_zero);
                let sad2 = _mm256_sad_epu8(data_b_1, v_zero);
                let sad3 = _mm256_sad_epu8(data_a_2, v_zero);
                let sad4 = _mm256_sad_epu8(data_b_2, v_zero);

                let s12 = _mm256_add_epi32(sad1, sad2);
                let s34 = _mm256_add_epi32(sad3, sad4);
                let sum_sads_1 = _mm256_add_epi32(s12, s34);

                let s12_x2 = _mm256_add_epi32(s12, s12);
                let inc_part_1 = _mm256_add_epi32(_mm256_add_epi32(s12_x2, sad1), sad3);

                v_s2_a = _mm256_add_epi32(
                    v_s2_a,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_a_1, weights), ones_i16),
                );
                v_s2_b = _mm256_add_epi32(
                    v_s2_b,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_b_1, weights), ones_i16),
                );
                v_s2_c = _mm256_add_epi32(
                    v_s2_c,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_a_2, weights), ones_i16),
                );
                v_s2_d = _mm256_add_epi32(
                    v_s2_d,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_b_2, weights), ones_i16),
                );

                let data_a_3 = _mm256_loadu_si256(ptr.add(128) as *const __m256i);
                let data_b_3 = _mm256_loadu_si256(ptr.add(160) as *const __m256i);
                let data_a_4 = _mm256_loadu_si256(ptr.add(192) as *const __m256i);
                let data_b_4 = _mm256_loadu_si256(ptr.add(224) as *const __m256i);

                let sad5 = _mm256_sad_epu8(data_a_3, v_zero);
                let sad6 = _mm256_sad_epu8(data_b_3, v_zero);
                let sad7 = _mm256_sad_epu8(data_a_4, v_zero);
                let sad8 = _mm256_sad_epu8(data_b_4, v_zero);

                let s56 = _mm256_add_epi32(sad5, sad6);
                let s78 = _mm256_add_epi32(sad7, sad8);
                let sum_sads_2 = _mm256_add_epi32(s56, s78);

                let s56_x2 = _mm256_add_epi32(s56, s56);
                let inc_part_2 = _mm256_add_epi32(_mm256_add_epi32(s56_x2, sad5), sad7);

                v_s2_e = _mm256_add_epi32(
                    v_s2_e,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_a_3, weights), ones_i16),
                );
                v_s2_f = _mm256_add_epi32(
                    v_s2_f,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_b_3, weights), ones_i16),
                );
                v_s2_g = _mm256_add_epi32(
                    v_s2_g,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_a_4, weights), ones_i16),
                );
                v_s2_h = _mm256_add_epi32(
                    v_s2_h,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(data_b_4, weights), ones_i16),
                );

                v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                v_inc_acc_a = _mm256_add_epi32(v_inc_acc_a, inc_part_1);
                v_s1 = _mm256_add_epi32(v_s1, sum_sads_1);

                v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                v_inc_acc_a = _mm256_add_epi32(v_inc_acc_a, inc_part_2);
                v_s1 = _mm256_add_epi32(v_s1, sum_sads_2);

                ptr = ptr.add(256);
                chunk_n -= 256;
                len -= 256;
            }

            v_s2_a = _mm256_add_epi32(v_s2_a, v_s2_e);
            v_s2_b = _mm256_add_epi32(v_s2_b, v_s2_f);
            v_s2_c = _mm256_add_epi32(v_s2_c, v_s2_g);
            v_s2_d = _mm256_add_epi32(v_s2_d, v_s2_h);
        }

        while chunk_n >= 128 {
            let data_a_1 = _mm256_loadu_si256(ptr as *const __m256i);
            let data_b_1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
            let data_a_2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
            let data_b_2 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);

            let sad1 = _mm256_sad_epu8(data_a_1, v_zero);
            let sad2 = _mm256_sad_epu8(data_b_1, v_zero);
            let sad3 = _mm256_sad_epu8(data_a_2, v_zero);
            let sad4 = _mm256_sad_epu8(data_b_2, v_zero);

            let s12 = _mm256_add_epi32(sad1, sad2);
            let s34 = _mm256_add_epi32(sad3, sad4);
            let sum_sads = _mm256_add_epi32(s12, s34);

            let s12_x2 = _mm256_add_epi32(s12, s12);
            let inc_part = _mm256_add_epi32(_mm256_add_epi32(s12_x2, sad1), sad3);

            v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
            v_inc_acc_a = _mm256_add_epi32(v_inc_acc_a, inc_part);
            v_s1 = _mm256_add_epi32(v_s1, sum_sads);

            v_s2_a = _mm256_add_epi32(
                v_s2_a,
                _mm256_madd_epi16(_mm256_maddubs_epi16(data_a_1, weights), ones_i16),
            );
            v_s2_b = _mm256_add_epi32(
                v_s2_b,
                _mm256_madd_epi16(_mm256_maddubs_epi16(data_b_1, weights), ones_i16),
            );
            v_s2_c = _mm256_add_epi32(
                v_s2_c,
                _mm256_madd_epi16(_mm256_maddubs_epi16(data_a_2, weights), ones_i16),
            );
            v_s2_d = _mm256_add_epi32(
                v_s2_d,
                _mm256_madd_epi16(_mm256_maddubs_epi16(data_b_2, weights), ones_i16),
            );

            ptr = ptr.add(128);
            chunk_n -= 128;
            len -= 128;
        }

        let mut v_s2 = _mm256_add_epi32(
            _mm256_add_epi32(v_s2_a, v_s2_b),
            _mm256_add_epi32(v_s2_c, v_s2_d),
        );
        let mut v_s1_sums = _mm256_add_epi32(
            _mm256_slli_epi32(v_s1_acc, 7),
            _mm256_slli_epi32(v_inc_acc_a, 5),
        );

        let mut v_s2_acc_b = _mm256_setzero_si256();
        while chunk_n >= 64 {
            let data_a = _mm256_loadu_si256(ptr as *const __m256i);
            let data_b = _mm256_loadu_si256(ptr.add(32) as *const __m256i);

            let sad_a = _mm256_sad_epu8(data_a, v_zero);
            let sad_b = _mm256_sad_epu8(data_b, v_zero);

            v_s1_sums = _mm256_add_epi32(
                v_s1_sums,
                _mm256_add_epi32(_mm256_slli_epi32(v_s1, 6), _mm256_slli_epi32(sad_a, 5)),
            );
            v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi32(sad_a, sad_b));

            v_s2 = _mm256_add_epi32(
                v_s2,
                _mm256_madd_epi16(_mm256_maddubs_epi16(data_a, weights), ones_i16),
            );
            v_s2_acc_b = _mm256_add_epi32(
                v_s2_acc_b,
                _mm256_madd_epi16(_mm256_maddubs_epi16(data_b, weights), ones_i16),
            );

            ptr = ptr.add(64);
            chunk_n -= 64;
            len -= 64;
        }
        v_s2 = _mm256_add_epi32(v_s2, v_s2_acc_b);

        while chunk_n >= 32 {
            let d = _mm256_loadu_si256(ptr as *const __m256i);
            v_s1_sums = _mm256_add_epi32(v_s1_sums, _mm256_slli_epi32(v_s1, 5));
            v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(d, v_zero));
            v_s2 = _mm256_add_epi32(
                v_s2,
                _mm256_madd_epi16(_mm256_maddubs_epi16(d, weights), ones_i16),
            );

            ptr = ptr.add(32);
            chunk_n -= 32;
            len -= 32;
        }

        v_s2 = _mm256_add_epi32(v_s2, v_s1_sums);

        s1 = reduce_mod_65521(s1 + hsum_epi32_avx2(v_s1));
        s2 = reduce_mod_65521(s2 + hsum_epi32_avx2(v_s2));
    }

    if len >= 16 {
        let d = _mm_loadu_si128(ptr as *const __m128i);
        let sad = _mm_sad_epu8(d, _mm_setzero_si128());
        let s1_part = hsum_epi32_sse2(sad);

        s2 = reduce_mod_65521(s2 + s1 * 16);
        s1 += s1_part;

        let w_16 = _mm_set_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        let s = _mm_madd_epi16(_mm_maddubs_epi16(d, w_16), _mm_set1_epi16(1));
        s2 = reduce_mod_65521(s2 + hsum_epi32_sse2(s));

        ptr = ptr.add(16);
        len -= 16;
    }

    adler32_tail!(s1, s2, ptr, len);
    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn adler32_x86_avx2_vnni(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut data = p;

    if data.len() > 2048 {
        let align = (data.as_ptr() as usize) & 31;
        if align != 0 {
            let original_len_p = std::cmp::min(data.len(), 32 - align);
            let mut len_p = original_len_p;
            let mut ptr = data.as_ptr();
            while len_p >= 8 {
                adler32_chunk8!(s1, s2, ptr, len_p);
            }
            adler32_tail!(s1, s2, ptr, len_p);
            s1 = reduce_mod_65521(s1);
            s2 = reduce_mod_65521(s2);
            data = &data[original_len_p..];
        }
    }

    let ones = _mm256_set1_epi8(1);
    let mults = _mm256_set_epi8(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    );
    let v_zero = _mm256_setzero_si256();

    while data.len() >= 32 {
        let n = std::cmp::min(data.len(), AVX_BLOCK_SIZE) & !31;
        s2 = reduce_mod_65521(s2 + s1 * n as u32);

        let mut v_s1 = _mm256_setzero_si256();
        let mut v_s2 = _mm256_setzero_si256();
        let mut v_s1_sums = _mm256_setzero_si256();
        let mut chunk_n = n;

        if chunk_n >= 256 {
            let mut ptr = data.as_ptr();
            let mut v_s2_a = v_s2;
            let mut v_s2_b = _mm256_setzero_si256();
            let mut v_s2_c = _mm256_setzero_si256();
            let mut v_s2_d = _mm256_setzero_si256();
            let mut v_s2_e = _mm256_setzero_si256();
            let mut v_s2_f = _mm256_setzero_si256();
            let mut v_s2_g = _mm256_setzero_si256();
            let mut v_s2_h = _mm256_setzero_si256();

            while chunk_n >= 256 {
                let d1 = _mm256_loadu_si256(ptr as *const __m256i);
                v_s2_a = _mm256_dpbusd_avx_epi32(v_s2_a, d1, mults);
                let u1 = _mm256_dpbusd_avx_epi32(v_zero, d1, ones);

                let d2 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                v_s2_b = _mm256_dpbusd_avx_epi32(v_s2_b, d2, mults);
                let u2 = _mm256_dpbusd_avx_epi32(v_zero, d2, ones);

                let d3 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                v_s2_c = _mm256_dpbusd_avx_epi32(v_s2_c, d3, mults);
                let u3 = _mm256_dpbusd_avx_epi32(v_zero, d3, ones);

                let d4 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
                v_s2_d = _mm256_dpbusd_avx_epi32(v_s2_d, d4, mults);
                let u4 = _mm256_dpbusd_avx_epi32(v_zero, d4, ones);

                let u12 = _mm256_add_epi32(u1, u2);
                let u34 = _mm256_add_epi32(u3, u4);
                let total_u_a = _mm256_add_epi32(u12, u34);
                let inc_a = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(u12, u12), u1), u3);

                v_s1_sums = _mm256_add_epi32(
                    v_s1_sums,
                    _mm256_add_epi32(_mm256_slli_epi32(v_s1, 2), inc_a),
                );
                v_s1 = _mm256_add_epi32(v_s1, total_u_a);

                let d5 = _mm256_loadu_si256(ptr.add(128) as *const __m256i);
                v_s2_e = _mm256_dpbusd_avx_epi32(v_s2_e, d5, mults);
                let u5 = _mm256_dpbusd_avx_epi32(v_zero, d5, ones);

                let d6 = _mm256_loadu_si256(ptr.add(160) as *const __m256i);
                v_s2_f = _mm256_dpbusd_avx_epi32(v_s2_f, d6, mults);
                let u6 = _mm256_dpbusd_avx_epi32(v_zero, d6, ones);

                let d7 = _mm256_loadu_si256(ptr.add(192) as *const __m256i);
                v_s2_g = _mm256_dpbusd_avx_epi32(v_s2_g, d7, mults);
                let u7 = _mm256_dpbusd_avx_epi32(v_zero, d7, ones);

                let d8 = _mm256_loadu_si256(ptr.add(224) as *const __m256i);
                v_s2_h = _mm256_dpbusd_avx_epi32(v_s2_h, d8, mults);
                let u8 = _mm256_dpbusd_avx_epi32(v_zero, d8, ones);

                let u56 = _mm256_add_epi32(u5, u6);
                let u78 = _mm256_add_epi32(u7, u8);
                let total_u_b = _mm256_add_epi32(u56, u78);
                let inc_b = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(u56, u56), u5), u7);

                v_s1_sums = _mm256_add_epi32(
                    v_s1_sums,
                    _mm256_add_epi32(_mm256_slli_epi32(v_s1, 2), inc_b),
                );
                v_s1 = _mm256_add_epi32(v_s1, total_u_b);

                ptr = ptr.add(256);
                chunk_n -= 256;
            }
            v_s2 = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_add_epi32(v_s2_a, v_s2_b),
                    _mm256_add_epi32(v_s2_c, v_s2_d),
                ),
                _mm256_add_epi32(
                    _mm256_add_epi32(v_s2_e, v_s2_f),
                    _mm256_add_epi32(v_s2_g, v_s2_h),
                ),
            );
            let processed = ptr as usize - data.as_ptr() as usize;
            data = &data[processed..];
        }

        if chunk_n >= 128 {
            let mut ptr = data.as_ptr();
            let mut v_s2_a = _mm256_setzero_si256();
            let mut v_s2_b = _mm256_setzero_si256();
            let mut v_s2_c = _mm256_setzero_si256();
            let mut v_s2_d = _mm256_setzero_si256();

            while chunk_n >= 128 {
                let d1 = _mm256_loadu_si256(ptr as *const __m256i);
                let d2 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                let d3 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                let d4 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);

                let u1 = _mm256_dpbusd_avx_epi32(v_zero, d1, ones);
                let u2 = _mm256_dpbusd_avx_epi32(v_zero, d2, ones);
                let u3 = _mm256_dpbusd_avx_epi32(v_zero, d3, ones);
                let u4 = _mm256_dpbusd_avx_epi32(v_zero, d4, ones);

                v_s2_a = _mm256_dpbusd_avx_epi32(v_s2_a, d1, mults);
                v_s2_b = _mm256_dpbusd_avx_epi32(v_s2_b, d2, mults);
                v_s2_c = _mm256_dpbusd_avx_epi32(v_s2_c, d3, mults);
                v_s2_d = _mm256_dpbusd_avx_epi32(v_s2_d, d4, mults);

                let u12 = _mm256_add_epi32(u1, u2);
                let inc = _mm256_add_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(u12, u12)), u3);
                v_s1_sums = _mm256_add_epi32(
                    v_s1_sums,
                    _mm256_add_epi32(_mm256_slli_epi32(v_s1, 2), inc),
                );
                v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi32(u12, _mm256_add_epi32(u3, u4)));

                ptr = ptr.add(128);
                chunk_n -= 128;
            }
            v_s2 = _mm256_add_epi32(
                v_s2,
                _mm256_add_epi32(
                    _mm256_add_epi32(v_s2_a, v_s2_b),
                    _mm256_add_epi32(v_s2_c, v_s2_d),
                ),
            );
            let processed = ptr as usize - data.as_ptr() as usize;
            data = &data[processed..];
        }

        while chunk_n >= 32 {
            let d = _mm256_loadu_si256(data.as_ptr() as *const __m256i);
            v_s1_sums = _mm256_add_epi32(v_s1_sums, v_s1);
            v_s1 = _mm256_dpbusd_avx_epi32(v_s1, d, ones);
            v_s2 = _mm256_dpbusd_avx_epi32(v_s2, d, mults);
            data = &data[32..];
            chunk_n -= 32;
        }

        v_s2 = _mm256_add_epi32(v_s2, _mm256_slli_epi32(v_s1_sums, 5));

        s1 = reduce_mod_65521(s1 + hsum_epi32_avx2(v_s1));
        s2 = reduce_mod_65521(s2 + hsum_epi32_avx2(v_s2));
    }

    if data.len() >= 16 {
        let d = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let sad = _mm_sad_epu8(d, _mm_setzero_si128());
        let s1_part = hsum_epi32_sse2(sad);

        s2 = reduce_mod_65521(s2 + s1 * 16);
        s1 += s1_part;

        let w_16 = _mm_set_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        let s = _mm_madd_epi16(_mm_maddubs_epi16(d, w_16), _mm_set1_epi16(1));
        s2 = reduce_mod_65521(s2 + hsum_epi32_sse2(s));

        data = &data[16..];
    }

    let mut ptr = data.as_ptr();
    let mut len = data.len();
    adler32_tail!(s1, s2, ptr, len);
    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
