#![allow(dead_code)]
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{AVX_BLOCK_SIZE, VNNI_AVX2_BLOCK_SIZE, hsum_epi32_avx2, hsum_epi32_avx2_u64, hsum_epi32_sse2};
use crate::adler32::{reduce_mod_65521, reduce_mod_65521_u64};

#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn adler32_x86_avx2(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;

    let mut ptr = p.as_ptr();
    let mut len = p.len();

    if len < 32 {
        adler32_tail!(s1, s2, ptr, len);
        return (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1);
    }

    if len < 128 {
        let weights = _mm256_set_epi8(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            11, 12, 13, 14, 15, 16,
        );
        let ones_i16 = _mm256_set1_epi16(1);
        let v_zero = _mm256_setzero_si256();
        let n_rounded = len & !31;
        s2 += s1 * n_rounded as u32;
        let mut v_s1 = v_zero;
        let mut v_s1_sums = v_zero;
        let mut m_rem = v_zero;
        let mut chunk_n = n_rounded;
        while chunk_n >= 32 {
            let d = _mm256_loadu_si256(ptr as *const __m256i);
            v_s1_sums = _mm256_add_epi32(v_s1_sums, v_s1);
            v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(d, v_zero));
            m_rem = _mm256_add_epi16(m_rem, _mm256_maddubs_epi16(d, weights));
            ptr = ptr.add(32);
            chunk_n -= 32;
        }
        len -= n_rounded;
        let v_s2 = _mm256_add_epi32(
            _mm256_madd_epi16(m_rem, ones_i16),
            _mm256_slli_epi32(v_s1_sums, 5),
        );
        let s1_lo = hsum_epi32_sse2(_mm256_extracti128_si256(v_s1, 0));
        let s1_hi = hsum_epi32_sse2(_mm256_extracti128_si256(v_s1, 1));
        s1 += s1_lo + s1_hi;
        s2 += hsum_epi32_avx2(v_s2) + (s1_lo << 4);
        adler32_tail!(s1, s2, ptr, len);
        return (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1);
    }

    if len >= 32 {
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

        // Using [16..1, 16..1] keeps maddubs lanes <= 255*31 = 7905, so 4 vectors sum in i16
        // (<= 31620 <= 32767) before a single vpmaddwd. Missing +16*sum(bytes 0..16) is added
        // once per 5504-byte block using the already-accumulated low 128-bit lane of v_s1.
        let weights = _mm256_set_epi8(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            11, 12, 13, 14, 15, 16,
        );
        let ones_i16 = _mm256_set1_epi16(1);
        let v_zero = _mm256_setzero_si256();

        while len >= 32 {
            let n_rounded = std::cmp::min(len, AVX_BLOCK_SIZE) & !31;
            s2 = reduce_mod_65521(s2 + s1 * n_rounded as u32);

            let mut v_s1 = _mm256_setzero_si256();
            let mut v_s1_acc = _mm256_setzero_si256();
            let mut v_inc_acc = _mm256_setzero_si256();
            let mut v_s2_a = _mm256_setzero_si256();
            let mut v_s2_b = _mm256_setzero_si256();

            let mut chunk_n = n_rounded;

            while chunk_n >= 256 {
                let d0 = _mm256_loadu_si256(ptr as *const __m256i);
                let d1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                let d2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                let d3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);

                let m01 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(d0, weights),
                    _mm256_maddubs_epi16(d1, weights),
                );
                let m23 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(d2, weights),
                    _mm256_maddubs_epi16(d3, weights),
                );
                v_s2_a = _mm256_add_epi32(
                    v_s2_a,
                    _mm256_madd_epi16(_mm256_add_epi16(m01, m23), ones_i16),
                );

                let sad0 = _mm256_sad_epu8(d0, v_zero);
                let sad1 = _mm256_sad_epu8(d1, v_zero);
                let sad2 = _mm256_sad_epu8(d2, v_zero);
                let sad3 = _mm256_sad_epu8(d3, v_zero);
                let s01 = _mm256_add_epi32(sad0, sad1);
                let s23 = _mm256_add_epi32(sad2, sad3);
                let inc_1 = _mm256_add_epi32(_mm256_add_epi32(s01, s01), _mm256_add_epi32(sad0, sad2));
                v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                v_inc_acc = _mm256_add_epi32(v_inc_acc, inc_1);
                v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi32(s01, s23));

                let d4 = _mm256_loadu_si256(ptr.add(128) as *const __m256i);
                let d5 = _mm256_loadu_si256(ptr.add(160) as *const __m256i);
                let d6 = _mm256_loadu_si256(ptr.add(192) as *const __m256i);
                let d7 = _mm256_loadu_si256(ptr.add(224) as *const __m256i);

                let m45 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(d4, weights),
                    _mm256_maddubs_epi16(d5, weights),
                );
                let m67 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(d6, weights),
                    _mm256_maddubs_epi16(d7, weights),
                );
                v_s2_b = _mm256_add_epi32(
                    v_s2_b,
                    _mm256_madd_epi16(_mm256_add_epi16(m45, m67), ones_i16),
                );

                let sad4 = _mm256_sad_epu8(d4, v_zero);
                let sad5 = _mm256_sad_epu8(d5, v_zero);
                let sad6 = _mm256_sad_epu8(d6, v_zero);
                let sad7 = _mm256_sad_epu8(d7, v_zero);
                let s45 = _mm256_add_epi32(sad4, sad5);
                let s67 = _mm256_add_epi32(sad6, sad7);
                let inc_2 = _mm256_add_epi32(_mm256_add_epi32(s45, s45), _mm256_add_epi32(sad4, sad6));
                v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                v_inc_acc = _mm256_add_epi32(v_inc_acc, inc_2);
                v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi32(s45, s67));

                ptr = ptr.add(256);
                chunk_n -= 256;
                len -= 256;
            }

            if chunk_n >= 128 {
                let d0 = _mm256_loadu_si256(ptr as *const __m256i);
                let d1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                let d2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                let d3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);

                let m01 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(d0, weights),
                    _mm256_maddubs_epi16(d1, weights),
                );
                let m23 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(d2, weights),
                    _mm256_maddubs_epi16(d3, weights),
                );
                v_s2_a = _mm256_add_epi32(
                    v_s2_a,
                    _mm256_madd_epi16(_mm256_add_epi16(m01, m23), ones_i16),
                );

                let sad0 = _mm256_sad_epu8(d0, v_zero);
                let sad1 = _mm256_sad_epu8(d1, v_zero);
                let sad2 = _mm256_sad_epu8(d2, v_zero);
                let sad3 = _mm256_sad_epu8(d3, v_zero);
                let s01 = _mm256_add_epi32(sad0, sad1);
                let s23 = _mm256_add_epi32(sad2, sad3);
                let inc = _mm256_add_epi32(_mm256_add_epi32(s01, s01), _mm256_add_epi32(sad0, sad2));
                v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                v_inc_acc = _mm256_add_epi32(v_inc_acc, inc);
                v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi32(s01, s23));

                ptr = ptr.add(128);
                chunk_n -= 128;
                len -= 128;
            }

            let mut v_s2 = _mm256_add_epi32(v_s2_a, v_s2_b);
            let mut v_s1_sums = _mm256_add_epi32(
                _mm256_slli_epi32(v_s1_acc, 7),
                _mm256_slli_epi32(v_inc_acc, 5),
            );

            let mut m_rem = _mm256_setzero_si256();
            while chunk_n >= 32 {
                let d = _mm256_loadu_si256(ptr as *const __m256i);
                v_s1_sums = _mm256_add_epi32(v_s1_sums, _mm256_slli_epi32(v_s1, 5));
                v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(d, v_zero));
                m_rem = _mm256_add_epi16(m_rem, _mm256_maddubs_epi16(d, weights));

                ptr = ptr.add(32);
                chunk_n -= 32;
                len -= 32;
            }
            v_s2 = _mm256_add_epi32(v_s2, _mm256_madd_epi16(m_rem, ones_i16));
            v_s2 = _mm256_add_epi32(v_s2, v_s1_sums);

            let s1_lo = hsum_epi32_sse2(_mm256_extracti128_si256(v_s1, 0));
            let s1_hi = hsum_epi32_sse2(_mm256_extracti128_si256(v_s1, 1));
            s1 = reduce_mod_65521(s1 + s1_lo + s1_hi);
            s2 = reduce_mod_65521(s2 + hsum_epi32_avx2(v_s2) + (s1_lo << 4));
        }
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
        let n = std::cmp::min(data.len(), VNNI_AVX2_BLOCK_SIZE) & !31;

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

        let s1_add = hsum_epi32_avx2(v_s1);
        let s2_add = hsum_epi32_avx2_u64(v_s2) + (hsum_epi32_avx2_u64(v_s1_sums) << 5);

        s2 = reduce_mod_65521_u64(s2 as u64 + s1 as u64 * n as u64 + s2_add);
        s1 = reduce_mod_65521(s1 + s1_add);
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
