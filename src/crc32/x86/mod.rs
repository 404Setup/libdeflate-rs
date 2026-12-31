#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::crc32_tables::*;

#[inline(always)]
pub(super) unsafe fn fold_vec128(dst: __m128i, src: __m128i, mults: __m128i) -> __m128i {
    let t1 = _mm_clmulepi64_si128(dst, mults, 0x00);
    let t2 = _mm_clmulepi64_si128(dst, mults, 0x11);
    _mm_xor_si128(src, _mm_xor_si128(t1, t2))
}

#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(super) unsafe fn finalize_crc128(
    mut x0: __m128i,
    mults_128b: __m128i,
    barrett_reduction_constants: __m128i,
    tail: &[u8],
) -> u32 {
    x0 = _mm_xor_si128(
        _mm_clmulepi64_si128(x0, mults_128b, 0x10),
        _mm_srli_si128(x0, 8),
    );
    let mut x1 = _mm_clmulepi64_si128(x0, barrett_reduction_constants, 0x00);
    x1 = _mm_clmulepi64_si128(x1, barrett_reduction_constants, 0x10);
    x0 = _mm_xor_si128(x0, x1);

    let mut res = _mm_extract_epi32(x0, 2) as u32;
    if !tail.is_empty() {
        res = crate::crc32::crc32_slice8(res, tail);
    }
    res
}

#[allow(dead_code)]
#[target_feature(enable = "pclmulqdq", enable = "sse4.1")]
pub unsafe fn crc32_x86_pclmulqdq(crc: u32, p: &[u8]) -> u32 {
    let mut len = p.len();
    let mut data = p;

    if len < 16 {
        return crate::crc32::crc32_slice8(crc, data);
    }

    let mults_128b = _mm_set_epi64x(CRC32_X95_MODG as i64, CRC32_X159_MODG as i64);
    let mults_256b = _mm_set_epi64x(CRC32_X223_MODG as i64, CRC32_X287_MODG as i64);
    let barrett_reduction_constants = _mm_set_epi64x(
        CRC32_BARRETT_CONSTANT_2 as i64,
        CRC32_BARRETT_CONSTANT_1 as i64,
    );

    let mut x0 = _mm_cvtsi32_si128(crc as i32);

    if len > 65536 {
        let align = (data.as_ptr() as usize) & 15;
        if align != 0 {
            let prefix = 16 - align;
            let aligned_crc = crate::crc32::crc32_slice8(crc, &data[..prefix]);
            data = &data[prefix..];
            len -= prefix;
            x0 = _mm_cvtsi32_si128(aligned_crc as i32);
        }
    }

    if len >= 64 {
        let mults_512b = _mm_set_epi64x(CRC32_X479_MODG as i64, CRC32_X543_MODG as i64);
        let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
        let v2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
        let v3 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);

        x0 = _mm_xor_si128(x0, v0);
        let mut x1 = v1;
        let mut x2 = v2;
        let mut x3 = v3;

        data = &data[64..];
        len -= 64;

        if len >= 64 {
            let mut x4 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let mut x5 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
            let mut x6 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
            let mut x7 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);

            data = &data[64..];
            len -= 64;

            if len >= 128 {
                let mults_1024b = _mm_set_epi64x(CRC32_X991_MODG as i64, CRC32_X1055_MODG as i64);
                let mut ptr = data.as_ptr();
                while len >= 128 {
                    let v0 = _mm_loadu_si128(ptr as *const __m128i);
                    let v1 = _mm_loadu_si128(ptr.add(16) as *const __m128i);
                    let v2 = _mm_loadu_si128(ptr.add(32) as *const __m128i);
                    let v3 = _mm_loadu_si128(ptr.add(48) as *const __m128i);
                    let v4 = _mm_loadu_si128(ptr.add(64) as *const __m128i);
                    let v5 = _mm_loadu_si128(ptr.add(80) as *const __m128i);
                    let v6 = _mm_loadu_si128(ptr.add(96) as *const __m128i);
                    let v7 = _mm_loadu_si128(ptr.add(112) as *const __m128i);

                    x0 = fold_vec128(x0, v0, mults_1024b);
                    x1 = fold_vec128(x1, v1, mults_1024b);
                    x2 = fold_vec128(x2, v2, mults_1024b);
                    x3 = fold_vec128(x3, v3, mults_1024b);
                    x4 = fold_vec128(x4, v4, mults_1024b);
                    x5 = fold_vec128(x5, v5, mults_1024b);
                    x6 = fold_vec128(x6, v6, mults_1024b);
                    x7 = fold_vec128(x7, v7, mults_1024b);

                    ptr = ptr.add(128);
                    len -= 128;
                }
                let consumed = ptr.offset_from(data.as_ptr()) as usize;
                data = &data[consumed..];
            }

            x0 = fold_vec128(x0, x4, mults_512b);
            x1 = fold_vec128(x1, x5, mults_512b);
            x2 = fold_vec128(x2, x6, mults_512b);
            x3 = fold_vec128(x3, x7, mults_512b);
        }

        while len >= 64 {
            let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
            let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
            let v2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
            let v3 = _mm_loadu_si128(data.as_ptr().add(48) as *const __m128i);

            x0 = fold_vec128(x0, v0, mults_512b);
            x1 = fold_vec128(x1, v1, mults_512b);
            x2 = fold_vec128(x2, v2, mults_512b);
            x3 = fold_vec128(x3, v3, mults_512b);

            data = &data[64..];
            len -= 64;
        }

        let x0_new = fold_vec128(x0, x2, mults_256b);
        let x1_new = fold_vec128(x1, x3, mults_256b);
        x0 = fold_vec128(x0_new, x1_new, mults_128b);
    } else if len >= 48 {
        let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);
        let v2 = _mm_loadu_si128(data.as_ptr().add(32) as *const __m128i);
        x0 = _mm_xor_si128(x0, v0);

        let t1 = fold_vec128(x0, v2, mults_256b);
        x0 = fold_vec128(v1, t1, mults_128b);

        data = &data[48..];
        len -= 48;
    } else {
        let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        x0 = _mm_xor_si128(x0, v0);
        data = &data[16..];
        len -= 16;
    }

    while len >= 32 {
        let v0 = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        let v1 = _mm_loadu_si128(data.as_ptr().add(16) as *const __m128i);

        let t1 = fold_vec128(x0, _mm_setzero_si128(), mults_256b);
        let t2 = fold_vec128(v0, v1, mults_128b);
        x0 = _mm_xor_si128(t1, t2);

        data = &data[32..];
        len -= 32;
    }

    if len >= 16 {
        let v_data = _mm_loadu_si128(data.as_ptr() as *const __m128i);
        x0 = fold_vec128(x0, v_data, mults_128b);
        data = &data[16..];
    }

    finalize_crc128(x0, mults_128b, barrett_reduction_constants, data)
}

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;

#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use self::avx2::crc32_x86_vpclmulqdq_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use self::avx512::crc32_x86_vpclmulqdq_avx512_vl512;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc32::crc32_slice8;

    #[test]
    fn test_crc32_x86_kernels_all_alignments() {
        let data: Vec<u8> = (0..70_000).map(|i| (i * 29 + 7) as u8).collect();
        let lengths = [
            0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 47, 48, 63, 64, 96, 127, 128, 192, 255, 256, 384,
            511, 512, 768, 1024, 65536, 65600,
        ];
        for align in [0, 1, 7, 16, 31, 63] {
            for &len in &lengths {
                let s = &data[align..align + len];
                let expected = crc32_slice8(0xFFFF_FFFF, s);
                if is_x86_feature_detected!("pclmulqdq") && is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe { crc32_x86_pclmulqdq(0xFFFF_FFFF, s) },
                        expected,
                        "pclmul align={align} len={len}"
                    );
                }
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("vpclmulqdq")
                    && is_x86_feature_detected!("pclmulqdq")
                    && is_x86_feature_detected!("sse4.1")
                {
                    assert_eq!(
                        unsafe { crc32_x86_vpclmulqdq_avx2(0xFFFF_FFFF, s) },
                        expected,
                        "avx2_vpclmul align={align} len={len}"
                    );
                }
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("vpclmulqdq")
                    && is_x86_feature_detected!("pclmulqdq")
                    && is_x86_feature_detected!("sse4.1")
                {
                    assert_eq!(
                        unsafe { crc32_x86_vpclmulqdq_avx512_vl512(0xFFFF_FFFF, s) },
                        expected,
                        "avx512_vpclmul align={align} len={len}"
                    );
                }
            }
        }
    }
}
