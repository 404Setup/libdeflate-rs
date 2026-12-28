#![allow(dead_code)]
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{AVX_BLOCK_SIZE, hsum_epi32_avx2};
use crate::adler32::reduce_mod_65521;

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn adler32_x86_avx512_vnni(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut data = p;

    if data.len() > 2048 {
        let align = (data.as_ptr() as usize) & 63;
        if align != 0 {
            let original_len_p = std::cmp::min(data.len(), 64 - align);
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

    let ones_u8 = _mm512_set1_epi8(1);
    let mults = _mm512_set_epi8(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    );
    let v_zero = _mm512_setzero_si512();

    while data.len() >= 64 {
        let n = std::cmp::min(data.len(), AVX_BLOCK_SIZE) & !63;
        s2 = reduce_mod_65521(s2 + s1 * n as u32);

        let mut v_s1 = _mm512_setzero_si512();
        let mut v_s2 = _mm512_setzero_si512();
        let mut v_s1_sums = _mm512_setzero_si512();
        let mut chunk_n = n;

        if chunk_n >= 256 {
            let mut ptr = data.as_ptr();
            let mut v_s2_a = _mm512_setzero_si512();
            let mut v_s2_b = _mm512_setzero_si512();
            let mut v_s2_c = _mm512_setzero_si512();
            let mut v_s2_d = _mm512_setzero_si512();

            while chunk_n >= 256 {
                let d1 = _mm512_loadu_si512(ptr as *const _);
                let d2 = _mm512_loadu_si512(ptr.add(64) as *const _);
                let d3 = _mm512_loadu_si512(ptr.add(128) as *const _);
                let d4 = _mm512_loadu_si512(ptr.add(192) as *const _);

                v_s2_a = _mm512_dpbusd_epi32(v_s2_a, d1, mults);
                v_s2_b = _mm512_dpbusd_epi32(v_s2_b, d2, mults);
                v_s2_c = _mm512_dpbusd_epi32(v_s2_c, d3, mults);
                v_s2_d = _mm512_dpbusd_epi32(v_s2_d, d4, mults);

                let u1 = _mm512_dpbusd_epi32(v_zero, d1, ones_u8);
                let u2 = _mm512_dpbusd_epi32(v_zero, d2, ones_u8);
                let u3 = _mm512_dpbusd_epi32(v_zero, d3, ones_u8);
                let u4 = _mm512_dpbusd_epi32(v_zero, d4, ones_u8);

                let u12 = _mm512_add_epi32(u1, u2);
                let inc = _mm512_add_epi32(_mm512_add_epi32(u1, _mm512_add_epi32(u12, u12)), u3);
                v_s1_sums = _mm512_add_epi32(
                    v_s1_sums,
                    _mm512_add_epi32(_mm512_slli_epi32(v_s1, 2), inc),
                );
                v_s1 = _mm512_add_epi32(v_s1, _mm512_add_epi32(u12, _mm512_add_epi32(u3, u4)));

                ptr = ptr.add(256);
                chunk_n -= 256;
            }

            v_s2 = _mm512_add_epi32(v_s2, _mm512_add_epi32(v_s2_a, v_s2_b));
            v_s2 = _mm512_add_epi32(v_s2, _mm512_add_epi32(v_s2_c, v_s2_d));

            let processed = ptr as usize - data.as_ptr() as usize;
            data = &data[processed..];
        }

        while chunk_n >= 128 {
            let d1 = _mm512_loadu_si512(data.as_ptr() as *const _);
            let d2 = _mm512_loadu_si512(data.as_ptr().add(64) as *const _);

            let u1 = _mm512_dpbusd_epi32(v_zero, d1, ones_u8);
            let u2 = _mm512_dpbusd_epi32(v_zero, d2, ones_u8);

            v_s2 = _mm512_dpbusd_epi32(v_s2, d1, mults);
            v_s2 = _mm512_dpbusd_epi32(v_s2, d2, mults);

            let s1_x2 = _mm512_add_epi32(v_s1, v_s1);
            v_s1_sums = _mm512_add_epi32(v_s1_sums, _mm512_add_epi32(s1_x2, u1));
            v_s1 = _mm512_add_epi32(v_s1, _mm512_add_epi32(u1, u2));

            data = &data[128..];
            chunk_n -= 128;
        }

        while chunk_n >= 64 {
            let d = _mm512_loadu_si512(data.as_ptr() as *const _);
            v_s1_sums = _mm512_add_epi32(v_s1_sums, v_s1);
            v_s1 = _mm512_dpbusd_epi32(v_s1, d, ones_u8);
            v_s2 = _mm512_dpbusd_epi32(v_s2, d, mults);
            data = &data[64..];
            chunk_n -= 64;
        }

        v_s2 = _mm512_add_epi32(v_s2, _mm512_slli_epi32(v_s1_sums, 6));

        let v_s1_256 = _mm256_add_epi32(
            _mm512_extracti64x4_epi64(v_s1, 0),
            _mm512_extracti64x4_epi64(v_s1, 1),
        );
        let v_s2_256 = _mm256_add_epi32(
            _mm512_extracti64x4_epi64(v_s2, 0),
            _mm512_extracti64x4_epi64(v_s2, 1),
        );

        s1 = reduce_mod_65521(s1 + hsum_epi32_avx2(v_s1_256));
        s2 = reduce_mod_65521(s2 + hsum_epi32_avx2(v_s2_256));
    }

    if data.len() >= 32 {
        let d = _mm256_loadu_si256(data.as_ptr() as *const _);
        let ones_256 = _mm256_set1_epi8(1);
        let mults_256 = _mm256_set_epi8(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31, 32,
        );

        let u = _mm256_dpbusd_epi32(_mm256_setzero_si256(), d, ones_256);
        let p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), d, mults_256);

        let sum_u = hsum_epi32_avx2(u);
        let sum_p = hsum_epi32_avx2(p);

        s2 = reduce_mod_65521(s2 + s1 * 32 + sum_p);
        s1 = reduce_mod_65521(s1 + sum_u);

        data = &data[32..];
    }

    let mut ptr = data.as_ptr();
    let mut len = data.len();
    adler32_tail!(s1, s2, ptr, len);
    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
