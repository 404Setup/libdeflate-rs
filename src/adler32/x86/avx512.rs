#![allow(dead_code)]
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{AVX_BLOCK_SIZE, VNNI_AVX512_BLOCK_SIZE, hsum_epi32_avx2, hsum_epi32_avx2_u64};
use crate::adler32::{reduce_mod_65521, reduce_mod_65521_u64};

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn adler32_avx512_vnni_partial(
    s1: u32,
    s2: u32,
    ptr: *const u8,
    len: usize,
    ones_u8: __m512i,
    mults: __m512i,
    v_zero: __m512i,
) -> (u32, u32) {
    debug_assert!(len > 0 && len < 64);
    let k = (1u64 << len) - 1;
    let d = _mm512_maskz_loadu_epi8(k, ptr as *const _);
    // Active lanes i < len have weight (64 - i) - (64 - len) = len - i in 1..=len (positive i8);
    // masked-off lanes are zeroed by maskz_loadu_epi8.
    let w = _mm512_sub_epi8(mults, _mm512_set1_epi8((64 - len) as i8));
    let u = _mm512_dpbusd_epi32(v_zero, d, ones_u8);
    let p = _mm512_dpbusd_epi32(v_zero, d, w);
    let u256 = _mm256_add_epi32(
        _mm512_castsi512_si256(u),
        _mm512_extracti64x4_epi64(u, 1),
    );
    let p256 = _mm256_add_epi32(
        _mm512_castsi512_si256(p),
        _mm512_extracti64x4_epi64(p, 1),
    );
    let sum_u = hsum_epi32_avx2(u256);
    let sum_p = hsum_epi32_avx2(p256);
    let new_s2 = reduce_mod_65521(s2 + s1 * len as u32 + sum_p);
    let new_s1 = reduce_mod_65521(s1 + sum_u);
    (new_s1, new_s2)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn adler32_x86_avx512_vnni(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    if p.is_empty() {
        return (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1);
    }

    let mut data = p;
    let ones_u8 = _mm512_set1_epi8(1);
    let mults = _mm512_set_epi8(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    );
    let v_zero = _mm512_setzero_si512();

    if data.len() < 64 {
        let (ns1, ns2) =
            adler32_avx512_vnni_partial(s1, s2, data.as_ptr(), data.len(), ones_u8, mults, v_zero);
        return (ns2 << 16) | ns1;
    }

    if data.len() > 2048 {
        let align = (data.as_ptr() as usize) & 63;
        if align != 0 {
            let prefix = 64 - align;
            (s1, s2) =
                adler32_avx512_vnni_partial(s1, s2, data.as_ptr(), prefix, ones_u8, mults, v_zero);
            data = &data[prefix..];
        }
    }

    while data.len() >= 64 {
        let n = std::cmp::min(data.len(), VNNI_AVX512_BLOCK_SIZE) & !63;

        let mut v_s1 = _mm512_setzero_si512();
        let mut v_s2 = _mm512_setzero_si512();
        let mut v_s1_sums = _mm512_setzero_si512();
        let mut chunk_n = n;

        if chunk_n >= 512 {
            let mut ptr = data.as_ptr();
            let mut v_s2_a = _mm512_setzero_si512();
            let mut v_s2_b = _mm512_setzero_si512();
            let mut v_s2_c = _mm512_setzero_si512();
            let mut v_s2_d = _mm512_setzero_si512();
            let mut v_s2_e = _mm512_setzero_si512();
            let mut v_s2_f = _mm512_setzero_si512();
            let mut v_s2_g = _mm512_setzero_si512();
            let mut v_s2_h = _mm512_setzero_si512();

            let mut v_s1_a = _mm512_setzero_si512();
            let mut v_s1_b = _mm512_setzero_si512();
            let mut v_s1_c = _mm512_setzero_si512();
            let mut v_s1_d = _mm512_setzero_si512();
            let mut v_s1_e = _mm512_setzero_si512();
            let mut v_s1_f = _mm512_setzero_si512();
            let mut v_s1_g = _mm512_setzero_si512();
            let mut v_s1_h = _mm512_setzero_si512();

            let mut v_sums_a = _mm512_setzero_si512();
            let mut v_sums_b = _mm512_setzero_si512();
            let mut v_sums_c = _mm512_setzero_si512();
            let mut v_sums_d = _mm512_setzero_si512();
            let mut v_sums_e = _mm512_setzero_si512();
            let mut v_sums_f = _mm512_setzero_si512();
            let mut v_sums_g = _mm512_setzero_si512();
            let mut v_sums_h = _mm512_setzero_si512();

            while chunk_n >= 512 {
                let d0 = _mm512_loadu_si512(ptr as *const _);
                v_sums_a = _mm512_add_epi64(v_sums_a, v_s1_a);
                v_s1_a = _mm512_add_epi64(v_s1_a, _mm512_sad_epu8(d0, v_zero));
                v_s2_a = _mm512_dpbusd_epi32(v_s2_a, d0, mults);

                let d1 = _mm512_loadu_si512(ptr.add(64) as *const _);
                v_sums_b = _mm512_add_epi64(v_sums_b, v_s1_b);
                v_s1_b = _mm512_add_epi64(v_s1_b, _mm512_sad_epu8(d1, v_zero));
                v_s2_b = _mm512_dpbusd_epi32(v_s2_b, d1, mults);

                let d2 = _mm512_loadu_si512(ptr.add(128) as *const _);
                v_sums_c = _mm512_add_epi64(v_sums_c, v_s1_c);
                v_s1_c = _mm512_add_epi64(v_s1_c, _mm512_sad_epu8(d2, v_zero));
                v_s2_c = _mm512_dpbusd_epi32(v_s2_c, d2, mults);

                let d3 = _mm512_loadu_si512(ptr.add(192) as *const _);
                v_sums_d = _mm512_add_epi64(v_sums_d, v_s1_d);
                v_s1_d = _mm512_add_epi64(v_s1_d, _mm512_sad_epu8(d3, v_zero));
                v_s2_d = _mm512_dpbusd_epi32(v_s2_d, d3, mults);

                let d4 = _mm512_loadu_si512(ptr.add(256) as *const _);
                v_sums_e = _mm512_add_epi64(v_sums_e, v_s1_e);
                v_s1_e = _mm512_add_epi64(v_s1_e, _mm512_sad_epu8(d4, v_zero));
                v_s2_e = _mm512_dpbusd_epi32(v_s2_e, d4, mults);

                let d5 = _mm512_loadu_si512(ptr.add(320) as *const _);
                v_sums_f = _mm512_add_epi64(v_sums_f, v_s1_f);
                v_s1_f = _mm512_add_epi64(v_s1_f, _mm512_sad_epu8(d5, v_zero));
                v_s2_f = _mm512_dpbusd_epi32(v_s2_f, d5, mults);

                let d6 = _mm512_loadu_si512(ptr.add(384) as *const _);
                v_sums_g = _mm512_add_epi64(v_sums_g, v_s1_g);
                v_s1_g = _mm512_add_epi64(v_s1_g, _mm512_sad_epu8(d6, v_zero));
                v_s2_g = _mm512_dpbusd_epi32(v_s2_g, d6, mults);

                let d7 = _mm512_loadu_si512(ptr.add(448) as *const _);
                v_sums_h = _mm512_add_epi64(v_sums_h, v_s1_h);
                v_s1_h = _mm512_add_epi64(v_s1_h, _mm512_sad_epu8(d7, v_zero));
                v_s2_h = _mm512_dpbusd_epi32(v_s2_h, d7, mults);

                ptr = ptr.add(512);
                chunk_n -= 512;
            }

            let v_s1_ab = _mm512_add_epi64(v_s1_a, v_s1_b);
            let v_s1_cd = _mm512_add_epi64(v_s1_c, v_s1_d);
            let v_s1_ef = _mm512_add_epi64(v_s1_e, v_s1_f);
            let v_s1_gh = _mm512_add_epi64(v_s1_g, v_s1_h);
            let v_s1_03 = _mm512_add_epi64(v_s1_ab, v_s1_cd);
            let v_s1_47 = _mm512_add_epi64(v_s1_ef, v_s1_gh);
            v_s1 = _mm512_add_epi64(v_s1_03, v_s1_47);

            // Weight of lane j in iter k is 512*(m-1-k) + 64*(7-j) + (64-i).
            let v_sums_all = _mm512_add_epi64(
                _mm512_add_epi64(
                    _mm512_add_epi64(v_sums_a, v_sums_b),
                    _mm512_add_epi64(v_sums_c, v_sums_d),
                ),
                _mm512_add_epi64(
                    _mm512_add_epi64(v_sums_e, v_sums_f),
                    _mm512_add_epi64(v_sums_g, v_sums_h),
                ),
            );
            let phase_03 = _mm512_add_epi64(
                _mm512_slli_epi64(v_s1_03, 2),
                _mm512_add_epi64(_mm512_add_epi64(v_s1_a, _mm512_add_epi64(v_s1_ab, v_s1_ab)), v_s1_c),
            );
            let phase_47 = _mm512_add_epi64(
                _mm512_add_epi64(v_s1_e, _mm512_add_epi64(v_s1_ef, v_s1_ef)),
                v_s1_g,
            );
            v_s1_sums = _mm512_add_epi64(
                _mm512_slli_epi64(v_sums_all, 3),
                _mm512_add_epi64(phase_03, phase_47),
            );

            v_s2 = _mm512_add_epi32(
                _mm512_add_epi32(
                    _mm512_add_epi32(v_s2_a, v_s2_b),
                    _mm512_add_epi32(v_s2_c, v_s2_d),
                ),
                _mm512_add_epi32(
                    _mm512_add_epi32(v_s2_e, v_s2_f),
                    _mm512_add_epi32(v_s2_g, v_s2_h),
                ),
            );
            let processed = ptr as usize - data.as_ptr() as usize;
            data = &data[processed..];
        }

        if chunk_n >= 256 {
            let ptr = data.as_ptr();
            let d1 = _mm512_loadu_si512(ptr as *const _);
            let d2 = _mm512_loadu_si512(ptr.add(64) as *const _);
            let d3 = _mm512_loadu_si512(ptr.add(128) as *const _);
            let d4 = _mm512_loadu_si512(ptr.add(192) as *const _);

            let v_s2_a = _mm512_dpbusd_epi32(v_zero, d1, mults);
            let v_s2_b = _mm512_dpbusd_epi32(v_zero, d2, mults);
            let v_s2_c = _mm512_dpbusd_epi32(v_zero, d3, mults);
            let v_s2_d = _mm512_dpbusd_epi32(v_zero, d4, mults);

            let u1 = _mm512_sad_epu8(d1, v_zero);
            let u2 = _mm512_sad_epu8(d2, v_zero);
            let u3 = _mm512_sad_epu8(d3, v_zero);
            let u4 = _mm512_sad_epu8(d4, v_zero);

            let u12 = _mm512_add_epi64(u1, u2);
            let inc = _mm512_add_epi64(_mm512_add_epi64(u1, _mm512_add_epi64(u12, u12)), u3);
            v_s1_sums = _mm512_add_epi64(
                v_s1_sums,
                _mm512_add_epi64(_mm512_slli_epi64(v_s1, 2), inc),
            );
            v_s1 = _mm512_add_epi64(v_s1, _mm512_add_epi64(u12, _mm512_add_epi64(u3, u4)));
            v_s2 = _mm512_add_epi32(
                v_s2,
                _mm512_add_epi32(
                    _mm512_add_epi32(v_s2_a, v_s2_b),
                    _mm512_add_epi32(v_s2_c, v_s2_d),
                ),
            );
            data = &data[256..];
            chunk_n -= 256;
        }

        if chunk_n >= 128 {
            let d1 = _mm512_loadu_si512(data.as_ptr() as *const _);
            let d2 = _mm512_loadu_si512(data.as_ptr().add(64) as *const _);

            let u1 = _mm512_sad_epu8(d1, v_zero);
            let u2 = _mm512_sad_epu8(d2, v_zero);

            v_s2 = _mm512_dpbusd_epi32(v_s2, d1, mults);
            v_s2 = _mm512_dpbusd_epi32(v_s2, d2, mults);

            let s1_x2 = _mm512_add_epi64(v_s1, v_s1);
            v_s1_sums = _mm512_add_epi64(v_s1_sums, _mm512_add_epi64(s1_x2, u1));
            v_s1 = _mm512_add_epi64(v_s1, _mm512_add_epi64(u1, u2));

            data = &data[128..];
            chunk_n -= 128;
        }

        if chunk_n >= 64 {
            let d = _mm512_loadu_si512(data.as_ptr() as *const _);
            v_s1_sums = _mm512_add_epi64(v_s1_sums, v_s1);
            v_s1 = _mm512_add_epi64(v_s1, _mm512_sad_epu8(d, v_zero));
            v_s2 = _mm512_dpbusd_epi32(v_s2, d, mults);
            data = &data[64..];
        }

        let v_s1_256 = _mm256_add_epi64(
            _mm512_castsi512_si256(v_s1),
            _mm512_extracti64x4_epi64(v_s1, 1),
        );
        let v_s2_256 = _mm256_add_epi32(
            _mm512_castsi512_si256(v_s2),
            _mm512_extracti64x4_epi64(v_s2, 1),
        );
        let v_s1_sums_256 = _mm256_add_epi64(
            _mm512_castsi512_si256(v_s1_sums),
            _mm512_extracti64x4_epi64(v_s1_sums, 1),
        );

        let s1_128 = _mm_add_epi64(
            _mm256_castsi256_si128(v_s1_256),
            _mm256_extracti128_si256(v_s1_256, 1),
        );
        let s1_add = (_mm_cvtsi128_si64(s1_128) as u64)
            + (_mm_cvtsi128_si64(_mm_unpackhi_epi64(s1_128, s1_128)) as u64);

        let sums_128 = _mm_add_epi64(
            _mm256_castsi256_si128(v_s1_sums_256),
            _mm256_extracti128_si256(v_s1_sums_256, 1),
        );
        let s1_sums_u64 = (_mm_cvtsi128_si64(sums_128) as u64)
            + (_mm_cvtsi128_si64(_mm_unpackhi_epi64(sums_128, sums_128)) as u64);

        let s2_add = hsum_epi32_avx2_u64(v_s2_256) + (s1_sums_u64 << 6);

        s2 = reduce_mod_65521_u64(s2 as u64 + s1 as u64 * n as u64 + s2_add);
        s1 = reduce_mod_65521_u64(s1 as u64 + s1_add);
    }

    if !data.is_empty() {
        (s1, s2) =
            adler32_avx512_vnni_partial(s1, s2, data.as_ptr(), data.len(), ones_u8, mults, v_zero);
    }
    (s2 << 16) | s1
}

/// AVX-512BW (without VNNI) Adler-32 for CPUs such as Skylake-X / Cascade Lake.
/// Uses `[16..1] * 4` weights with 4-way `i16` accumulation before a single `vpmaddwd`,
/// restoring the `+48/+32/+16` lane weights once per 5504-byte block from `v_s1`.
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn adler32_x86_avx512_bw(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut ptr = p.as_ptr();
    let mut len = p.len();

    if len >= 64 {
        if len > 2048 {
            let align = (ptr as usize) & 63;
            if align != 0 {
                let original_len_p = std::cmp::min(len, 64 - align);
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

        let weights = _mm512_set_epi8(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3,
            4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        );
        let ones_i16 = _mm512_set1_epi16(1);
        let v_zero = _mm512_setzero_si512();

        while len >= 64 {
            let n = std::cmp::min(len, AVX_BLOCK_SIZE) & !63;
            s2 = reduce_mod_65521(s2 + s1 * n as u32);

            let mut v_s1 = _mm512_setzero_si512();
            let mut v_s1_sums = _mm512_setzero_si512();
            let mut v_s2 = _mm512_setzero_si512();
            let mut chunk_n = n;

            while chunk_n >= 256 {
                let d0 = _mm512_loadu_si512(ptr as *const _);
                let d1 = _mm512_loadu_si512(ptr.add(64) as *const _);
                let d2 = _mm512_loadu_si512(ptr.add(128) as *const _);
                let d3 = _mm512_loadu_si512(ptr.add(192) as *const _);

                let m01 = _mm512_add_epi16(
                    _mm512_maddubs_epi16(d0, weights),
                    _mm512_maddubs_epi16(d1, weights),
                );
                let m23 = _mm512_add_epi16(
                    _mm512_maddubs_epi16(d2, weights),
                    _mm512_maddubs_epi16(d3, weights),
                );
                v_s2 = _mm512_add_epi32(
                    v_s2,
                    _mm512_madd_epi16(_mm512_add_epi16(m01, m23), ones_i16),
                );

                let sad0 = _mm512_sad_epu8(d0, v_zero);
                let sad1 = _mm512_sad_epu8(d1, v_zero);
                let sad2 = _mm512_sad_epu8(d2, v_zero);
                let sad3 = _mm512_sad_epu8(d3, v_zero);
                let s01 = _mm512_add_epi32(sad0, sad1);
                let s23 = _mm512_add_epi32(sad2, sad3);
                let inc = _mm512_add_epi32(_mm512_add_epi32(s01, s01), _mm512_add_epi32(sad0, sad2));

                v_s1_sums = _mm512_add_epi32(
                    v_s1_sums,
                    _mm512_add_epi32(_mm512_slli_epi32(v_s1, 2), inc),
                );
                v_s1 = _mm512_add_epi32(v_s1, _mm512_add_epi32(s01, s23));

                ptr = ptr.add(256);
                chunk_n -= 256;
                len -= 256;
            }

            let mut m_rem = _mm512_setzero_si512();
            while chunk_n >= 64 {
                let d = _mm512_loadu_si512(ptr as *const _);
                v_s1_sums = _mm512_add_epi32(v_s1_sums, v_s1);
                v_s1 = _mm512_add_epi32(v_s1, _mm512_sad_epu8(d, v_zero));
                m_rem = _mm512_add_epi16(m_rem, _mm512_maddubs_epi16(d, weights));

                ptr = ptr.add(64);
                chunk_n -= 64;
                len -= 64;
            }
            v_s2 = _mm512_add_epi32(v_s2, _mm512_madd_epi16(m_rem, ones_i16));
            v_s2 = _mm512_add_epi32(v_s2, _mm512_slli_epi32(v_s1_sums, 6));

            let mut lanes = [0u64; 8];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, v_s1);
            let q0 = (lanes[0] + lanes[1]) as u32;
            let q1 = (lanes[2] + lanes[3]) as u32;
            let q2 = (lanes[4] + lanes[5]) as u32;
            let q3 = (lanes[6] + lanes[7]) as u32;
            let s1_missing = (q0 * 3 + q1 * 2 + q2) << 4;

            let v_s2_256 = _mm256_add_epi32(
                _mm512_extracti64x4_epi64(v_s2, 0),
                _mm512_extracti64x4_epi64(v_s2, 1),
            );
            s1 = reduce_mod_65521(s1 + q0 + q1 + q2 + q3);
            s2 = reduce_mod_65521(s2 + hsum_epi32_avx2(v_s2_256) + s1_missing);
        }
    }

    adler32_tail!(s1, s2, ptr, len);
    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
