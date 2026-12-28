#![allow(dead_code)]
use core::arch::x86_64::*;

use super::finalize_crc128;
use crate::crc32_tables::*;

#[inline]
#[target_feature(enable = "avx512f,avx512vl,vpclmulqdq")]
unsafe fn fold_vec512(dst: __m512i, src: __m512i, mults: __m512i) -> __m512i {
    _mm512_ternarylogic_epi32(
        _mm512_clmulepi64_epi128(dst, mults, 0x00),
        _mm512_clmulepi64_epi128(dst, mults, 0x11),
        src,
        0x96,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,vpclmulqdq")]
unsafe fn fold_vec128_avx512(dst: __m128i, src: __m128i, mults: __m128i) -> __m128i {
    _mm_ternarylogic_epi32(
        _mm_clmulepi64_si128(dst, mults, 0x00),
        _mm_clmulepi64_si128(dst, mults, 0x11),
        src,
        0x96,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,vpclmulqdq")]
unsafe fn fold_vec256_avx512(dst: __m256i, src: __m256i, mults: __m256i) -> __m256i {
    _mm256_ternarylogic_epi32(
        _mm256_clmulepi64_epi128(dst, mults, 0x00),
        _mm256_clmulepi64_epi128(dst, mults, 0x11),
        src,
        0x96,
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
unsafe fn fold_512_to_128(
    v0: __m512i,
    mut data: &[u8],
    mut len: usize,
    mults_128b: __m128i,
) -> (__m128i, &[u8]) {
    let mults_256b = _mm256_set_epi64x(
        CRC32_X223_MODG as i64,
        CRC32_X287_MODG as i64,
        CRC32_X223_MODG as i64,
        CRC32_X287_MODG as i64,
    );
    let mut y0 = fold_vec256_avx512(
        _mm512_extracti64x4_epi64(v0, 0),
        _mm512_extracti64x4_epi64(v0, 1),
        mults_256b,
    );
    if len >= 32 {
        y0 = fold_vec256_avx512(
            y0,
            _mm256_loadu_si256(data.as_ptr() as *const _),
            mults_256b,
        );
        data = &data[32..];
        len -= 32;
    }
    let mut x0 = fold_vec128_avx512(
        _mm256_extracti128_si256(y0, 0),
        _mm256_extracti128_si256(y0, 1),
        mults_128b,
    );
    if len >= 16 {
        x0 = fold_vec128_avx512(x0, _mm_loadu_si128(data.as_ptr() as *const _), mults_128b);
        data = &data[16..];
    }
    (x0, data)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
pub unsafe fn crc32_x86_vpclmulqdq_avx512_vl512(crc: u32, p: &[u8]) -> u32 {
    let mut len = p.len();
    let mut data = p;

    let mults_128b = _mm_set_epi64x(CRC32_X95_MODG as i64, CRC32_X159_MODG as i64);
    let barrett_reduction_constants = _mm_set_epi64x(
        CRC32_BARRETT_CONSTANT_2 as i64,
        CRC32_BARRETT_CONSTANT_1 as i64,
    );

    let mut x0 = _mm_cvtsi32_si128(crc as i32);

    if len < 512 {
        if len < 64 {
            if len < 16 {
                return crate::crc32::crc32_slice8(crc, data);
            }
            x0 = _mm_xor_si128(_mm_loadu_si128(data.as_ptr() as *const __m128i), x0);
            if len >= 32 {
                x0 = fold_vec128_avx512(
                    x0,
                    _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i),
                    mults_128b,
                );
                if len >= 48 {
                    x0 = fold_vec128_avx512(
                        x0,
                        _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i),
                        mults_128b,
                    );
                }
            }
            data = &data[len & !15..];
        } else {
            let mut v0 = _mm512_xor_si512(
                _mm512_loadu_si512(data.as_ptr() as *const _),
                _mm512_zextsi128_si512(x0),
            );
            if len >= 128 {
                let mut v1 = _mm512_loadu_si512(data.as_ptr().add(64) as *const _);
                let mults_1v = _mm512_set_epi64(
                    CRC32_X479_MODG as i64,
                    CRC32_X543_MODG as i64,
                    CRC32_X479_MODG as i64,
                    CRC32_X543_MODG as i64,
                    CRC32_X479_MODG as i64,
                    CRC32_X543_MODG as i64,
                    CRC32_X479_MODG as i64,
                    CRC32_X543_MODG as i64,
                );

                if len >= 256 {
                    let v2 = _mm512_loadu_si512(data.as_ptr().add(128) as *const _);
                    let v3 = _mm512_loadu_si512(data.as_ptr().add(192) as *const _);
                    data = &data[256..];
                    len -= 256;

                    let mults_2v = _mm512_set_epi64(
                        CRC32_X991_MODG as i64,
                        CRC32_X1055_MODG as i64,
                        CRC32_X991_MODG as i64,
                        CRC32_X1055_MODG as i64,
                        CRC32_X991_MODG as i64,
                        CRC32_X1055_MODG as i64,
                        CRC32_X991_MODG as i64,
                        CRC32_X1055_MODG as i64,
                    );
                    v0 = fold_vec512(v0, v2, mults_2v);
                    v1 = fold_vec512(v1, v3, mults_2v);

                    if len >= 128 {
                        v0 = fold_vec512(
                            v0,
                            _mm512_loadu_si512(data.as_ptr() as *const _),
                            mults_2v,
                        );
                        v1 = fold_vec512(
                            v1,
                            _mm512_loadu_si512(data.as_ptr().add(64) as *const _),
                            mults_2v,
                        );
                        data = &data[128..];
                        len -= 128;
                    }
                } else {
                    data = &data[128..];
                    len -= 128;
                }

                v0 = fold_vec512(v0, v1, mults_1v);
                if len >= 64 {
                    v0 = fold_vec512(v0, _mm512_loadu_si512(data.as_ptr() as *const _), mults_1v);
                    data = &data[64..];
                    len -= 64;
                }
            } else {
                data = &data[64..];
                len -= 64;
            }

            (x0, data) = fold_512_to_128(v0, data, len, mults_128b);
        }
    } else {
        let mut v0 = if len > 65536 && (data.as_ptr() as usize & 63) != 0 {
            let align = 64 - ((data.as_ptr() as usize) & 63);
            let current_crc = crate::crc32::crc32_slice8(crc, &data[..align]);
            data = &data[align..];
            len -= align;
            x0 = _mm_cvtsi32_si128(current_crc as i32);
            _mm512_xor_si512(
                _mm512_load_si512(data.as_ptr() as *const _),
                _mm512_zextsi128_si512(x0),
            )
        } else {
            _mm512_xor_si512(
                _mm512_loadu_si512(data.as_ptr() as *const _),
                _mm512_zextsi128_si512(x0),
            )
        };

        let mut v1 = _mm512_loadu_si512(data.as_ptr().add(64) as *const _);
        let mut v2 = _mm512_loadu_si512(data.as_ptr().add(128) as *const _);
        let mut v3 = _mm512_loadu_si512(data.as_ptr().add(192) as *const _);
        let mut v4 = _mm512_loadu_si512(data.as_ptr().add(256) as *const _);
        let mut v5 = _mm512_loadu_si512(data.as_ptr().add(320) as *const _);
        let mut v6 = _mm512_loadu_si512(data.as_ptr().add(384) as *const _);
        let mut v7 = _mm512_loadu_si512(data.as_ptr().add(448) as *const _);
        data = &data[512..];
        len -= 512;

        let mults_8v = _mm512_set_epi64(
            CRC32_X4063_MODG as i64,
            CRC32_X4127_MODG as i64,
            CRC32_X4063_MODG as i64,
            CRC32_X4127_MODG as i64,
            CRC32_X4063_MODG as i64,
            CRC32_X4127_MODG as i64,
            CRC32_X4063_MODG as i64,
            CRC32_X4127_MODG as i64,
        );

        while len >= 512 {
            v0 = fold_vec512(v0, _mm512_loadu_si512(data.as_ptr() as *const _), mults_8v);
            v1 = fold_vec512(
                v1,
                _mm512_loadu_si512(data.as_ptr().add(64) as *const _),
                mults_8v,
            );
            v2 = fold_vec512(
                v2,
                _mm512_loadu_si512(data.as_ptr().add(128) as *const _),
                mults_8v,
            );
            v3 = fold_vec512(
                v3,
                _mm512_loadu_si512(data.as_ptr().add(192) as *const _),
                mults_8v,
            );
            v4 = fold_vec512(
                v4,
                _mm512_loadu_si512(data.as_ptr().add(256) as *const _),
                mults_8v,
            );
            v5 = fold_vec512(
                v5,
                _mm512_loadu_si512(data.as_ptr().add(320) as *const _),
                mults_8v,
            );
            v6 = fold_vec512(
                v6,
                _mm512_loadu_si512(data.as_ptr().add(384) as *const _),
                mults_8v,
            );
            v7 = fold_vec512(
                v7,
                _mm512_loadu_si512(data.as_ptr().add(448) as *const _),
                mults_8v,
            );
            data = &data[512..];
            len -= 512;
        }

        let mults_4v = _mm512_set_epi64(
            CRC32_X2015_MODG as i64,
            CRC32_X2079_MODG as i64,
            CRC32_X2015_MODG as i64,
            CRC32_X2079_MODG as i64,
            CRC32_X2015_MODG as i64,
            CRC32_X2079_MODG as i64,
            CRC32_X2015_MODG as i64,
            CRC32_X2079_MODG as i64,
        );
        v0 = fold_vec512(v0, v4, mults_4v);
        v1 = fold_vec512(v1, v5, mults_4v);
        v2 = fold_vec512(v2, v6, mults_4v);
        v3 = fold_vec512(v3, v7, mults_4v);

        if len >= 256 {
            v0 = fold_vec512(v0, _mm512_loadu_si512(data.as_ptr() as *const _), mults_4v);
            v1 = fold_vec512(
                v1,
                _mm512_loadu_si512(data.as_ptr().add(64) as *const _),
                mults_4v,
            );
            v2 = fold_vec512(
                v2,
                _mm512_loadu_si512(data.as_ptr().add(128) as *const _),
                mults_4v,
            );
            v3 = fold_vec512(
                v3,
                _mm512_loadu_si512(data.as_ptr().add(192) as *const _),
                mults_4v,
            );
            data = &data[256..];
            len -= 256;
        }

        let mults_2v = _mm512_set_epi64(
            CRC32_X991_MODG as i64,
            CRC32_X1055_MODG as i64,
            CRC32_X991_MODG as i64,
            CRC32_X1055_MODG as i64,
            CRC32_X991_MODG as i64,
            CRC32_X1055_MODG as i64,
            CRC32_X991_MODG as i64,
            CRC32_X1055_MODG as i64,
        );
        v0 = fold_vec512(v0, v2, mults_2v);
        v1 = fold_vec512(v1, v3, mults_2v);

        if len >= 128 {
            v0 = fold_vec512(v0, _mm512_loadu_si512(data.as_ptr() as *const _), mults_2v);
            v1 = fold_vec512(
                v1,
                _mm512_loadu_si512(data.as_ptr().add(64) as *const _),
                mults_2v,
            );
            data = &data[128..];
            len -= 128;
        }

        let mults_1v = _mm512_set_epi64(
            CRC32_X479_MODG as i64,
            CRC32_X543_MODG as i64,
            CRC32_X479_MODG as i64,
            CRC32_X543_MODG as i64,
            CRC32_X479_MODG as i64,
            CRC32_X543_MODG as i64,
            CRC32_X479_MODG as i64,
            CRC32_X543_MODG as i64,
        );
        v0 = fold_vec512(v0, v1, mults_1v);

        if len >= 64 {
            v0 = fold_vec512(v0, _mm512_loadu_si512(data.as_ptr() as *const _), mults_1v);
            data = &data[64..];
            len -= 64;
        }

        (x0, data) = fold_512_to_128(v0, data, len, mults_128b);
    }

    finalize_crc128(x0, mults_128b, barrett_reduction_constants, data)
}
