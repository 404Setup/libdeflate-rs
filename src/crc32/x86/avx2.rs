#![allow(dead_code)]
use core::arch::x86_64::*;

use super::{finalize_crc128, fold_vec128};
use crate::crc32_tables::*;

#[inline(always)]
unsafe fn fold_vec256(dst: __m256i, src: __m256i, mults: __m256i) -> __m256i {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512vl"))]
    {
        _mm256_ternarylogic_epi32(
            _mm256_clmulepi64_epi128(dst, mults, 0x00),
            _mm256_clmulepi64_epi128(dst, mults, 0x11),
            src,
            0x96,
        )
    }
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512vl")))]
    {
        _mm256_xor_si256(
            _mm256_xor_si256(src, _mm256_clmulepi64_epi128(dst, mults, 0x00)),
            _mm256_clmulepi64_epi128(dst, mults, 0x11),
        )
    }
}

#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub unsafe fn crc32_x86_vpclmulqdq_avx2(crc: u32, p: &[u8]) -> u32 {
    let mut len = p.len();
    let mut data = p;

    let mults_128b = _mm_set_epi64x(CRC32_X95_MODG as i64, CRC32_X159_MODG as i64);
    let barrett_reduction_constants = _mm_set_epi64x(
        CRC32_BARRETT_CONSTANT_2 as i64,
        CRC32_BARRETT_CONSTANT_1 as i64,
    );

    let mut x0 = _mm_cvtsi32_si128(crc as i32);

    if len >= 128 {
        let mut v0;
        let mut v1;
        let mut v2;
        let mut v3;

        let mults_4v = _mm256_set_epi64x(
            CRC32_X991_MODG as i64,
            CRC32_X1055_MODG as i64,
            CRC32_X991_MODG as i64,
            CRC32_X1055_MODG as i64,
        );

        if len >= 256 {
            v0 = _mm256_loadu_si256(data.as_ptr() as *const _);
            v1 = _mm256_loadu_si256(data.as_ptr().add(32) as *const _);
            v2 = _mm256_loadu_si256(data.as_ptr().add(64) as *const _);
            v3 = _mm256_loadu_si256(data.as_ptr().add(96) as *const _);
            let mut v4 = _mm256_loadu_si256(data.as_ptr().add(128) as *const _);
            let mut v5 = _mm256_loadu_si256(data.as_ptr().add(160) as *const _);
            let mut v6 = _mm256_loadu_si256(data.as_ptr().add(192) as *const _);
            let mut v7 = _mm256_loadu_si256(data.as_ptr().add(224) as *const _);

            v0 = _mm256_xor_si256(v0, _mm256_set_m128i(_mm_setzero_si128(), x0));
            data = &data[256..];
            len -= 256;

            let mults_8v = _mm256_set_epi64x(
                CRC32_X2015_MODG as i64,
                CRC32_X2079_MODG as i64,
                CRC32_X2015_MODG as i64,
                CRC32_X2079_MODG as i64,
            );

            while len >= 256 {
                v0 = fold_vec256(v0, _mm256_loadu_si256(data.as_ptr() as *const _), mults_8v);
                v1 = fold_vec256(
                    v1,
                    _mm256_loadu_si256(data.as_ptr().add(32) as *const _),
                    mults_8v,
                );
                v2 = fold_vec256(
                    v2,
                    _mm256_loadu_si256(data.as_ptr().add(64) as *const _),
                    mults_8v,
                );
                v3 = fold_vec256(
                    v3,
                    _mm256_loadu_si256(data.as_ptr().add(96) as *const _),
                    mults_8v,
                );
                v4 = fold_vec256(
                    v4,
                    _mm256_loadu_si256(data.as_ptr().add(128) as *const _),
                    mults_8v,
                );
                v5 = fold_vec256(
                    v5,
                    _mm256_loadu_si256(data.as_ptr().add(160) as *const _),
                    mults_8v,
                );
                v6 = fold_vec256(
                    v6,
                    _mm256_loadu_si256(data.as_ptr().add(192) as *const _),
                    mults_8v,
                );
                v7 = fold_vec256(
                    v7,
                    _mm256_loadu_si256(data.as_ptr().add(224) as *const _),
                    mults_8v,
                );
                data = &data[256..];
                len -= 256;
            }

            v0 = fold_vec256(v0, v4, mults_4v);
            v1 = fold_vec256(v1, v5, mults_4v);
            v2 = fold_vec256(v2, v6, mults_4v);
            v3 = fold_vec256(v3, v7, mults_4v);
        } else {
            v0 = _mm256_loadu_si256(data.as_ptr() as *const _);
            v1 = _mm256_loadu_si256(data.as_ptr().add(32) as *const _);
            v2 = _mm256_loadu_si256(data.as_ptr().add(64) as *const _);
            v3 = _mm256_loadu_si256(data.as_ptr().add(96) as *const _);
            v0 = _mm256_xor_si256(v0, _mm256_set_m128i(_mm_setzero_si128(), x0));
            data = &data[128..];
            len -= 128;
        }

        while len >= 128 {
            v0 = fold_vec256(v0, _mm256_loadu_si256(data.as_ptr() as *const _), mults_4v);
            v1 = fold_vec256(
                v1,
                _mm256_loadu_si256(data.as_ptr().add(32) as *const _),
                mults_4v,
            );
            v2 = fold_vec256(
                v2,
                _mm256_loadu_si256(data.as_ptr().add(64) as *const _),
                mults_4v,
            );
            v3 = fold_vec256(
                v3,
                _mm256_loadu_si256(data.as_ptr().add(96) as *const _),
                mults_4v,
            );
            data = &data[128..];
            len -= 128;
        }

        let mults_2v = _mm256_set_epi64x(
            CRC32_X479_MODG as i64,
            CRC32_X543_MODG as i64,
            CRC32_X479_MODG as i64,
            CRC32_X543_MODG as i64,
        );
        v0 = fold_vec256(v0, v2, mults_2v);
        v1 = fold_vec256(v1, v3, mults_2v);

        let mults_1v = _mm256_set_epi64x(
            CRC32_X223_MODG as i64,
            CRC32_X287_MODG as i64,
            CRC32_X223_MODG as i64,
            CRC32_X287_MODG as i64,
        );
        v0 = fold_vec256(v0, v1, mults_1v);

        x0 = fold_vec128(
            _mm256_extracti128_si256(v0, 0),
            _mm256_extracti128_si256(v0, 1),
            mults_128b,
        );
    } else {
        if len < 16 {
            return crate::crc32::crc32_slice8(crc, data);
        }

        if len >= 64 {
            let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
            let v2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
            let v3 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);

            let t1 = fold_vec128(_mm_xor_si128(v0, x0), v1, mults_128b);
            let t2 = fold_vec128(v2, v3, mults_128b);
            let mults_256b = _mm_set_epi64x(CRC32_X223_MODG as i64, CRC32_X287_MODG as i64);
            x0 = fold_vec128(t1, t2, mults_256b);

            data = &data[64..];
            len -= 64;
        } else if len >= 32 {
            let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
            x0 = fold_vec128(_mm_xor_si128(v0, x0), v1, mults_128b);
            data = &data[32..];
            len -= 32;
        } else {
            x0 = _mm_xor_si128(_mm_loadu_si128(data.as_ptr() as *const __m128i), x0);
            data = &data[16..];
            len -= 16;
        }
    }

    if len >= 64 {
        let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
        let v2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
        let v3 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);

        let t1 = fold_vec128(v0, v1, mults_128b);
        let t2 = fold_vec128(v2, v3, mults_128b);
        let mults_256b = _mm_set_epi64x(CRC32_X223_MODG as i64, CRC32_X287_MODG as i64);
        let t3 = fold_vec128(t1, t2, mults_256b);
        let mults_512b = _mm_set_epi64x(CRC32_X479_MODG as i64, CRC32_X543_MODG as i64);
        x0 = fold_vec128(x0, t3, mults_512b);

        data = &data[64..];
        len -= 64;
    }

    if len >= 32 {
        let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
        let t1 = fold_vec128(v0, v1, mults_128b);
        let mults_256b = _mm_set_epi64x(CRC32_X223_MODG as i64, CRC32_X287_MODG as i64);
        x0 = fold_vec128(x0, t1, mults_256b);

        data = &data[32..];
        len -= 32;
    }

    if len >= 16 {
        x0 = fold_vec128(
            x0,
            _mm_loadu_si128(data.as_ptr() as *const __m128i),
            mults_128b,
        );
        data = &data[16..];
    }

    finalize_crc128(x0, mults_128b, barrett_reduction_constants, data)
}
