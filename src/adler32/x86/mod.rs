#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub(super) const BLOCK_SIZE: usize = 4096;
/// Largest multiple of 64 below zlib's NMAX (5552); safe against u32 overflow for all 0xFF input.
pub(super) const AVX_BLOCK_SIZE: usize = 5504;
/// Safe block sizes when accumulating per-lane `v_s2` and `v_s1_sums` separately in `u32`
/// and summing horizontally in `u64` (keeps `v_s1_sums <= 534M << u32::MAX`).
pub(super) const VNNI_AVX2_BLOCK_SIZE: usize = 32768;
pub(super) const VNNI_AVX512_BLOCK_SIZE: usize = 65536;

macro_rules! adler32_chunk8 {
    ($s1:expr, $s2:expr, $ptr:expr, $len:expr) => {
        let v = ($ptr as *const u64).read_unaligned();
        let v_lo = v as u32;
        let v_hi = (v >> 32) as u32;

        let b0 = v_lo & 0xFF;
        let b1 = (v_lo >> 8) & 0xFF;
        let b2 = (v_lo >> 16) & 0xFF;
        let b3 = v_lo >> 24;

        let b4 = v_hi & 0xFF;
        let b5 = (v_hi >> 8) & 0xFF;
        let b6 = (v_hi >> 16) & 0xFF;
        let b7 = v_hi >> 24;

        $s2 += ($s1 << 3)
            + (b0 << 3)
            + b1.wrapping_mul(7)
            + b2.wrapping_mul(6)
            + b3.wrapping_mul(5)
            + (b4 << 2)
            + b5.wrapping_mul(3)
            + (b6 << 1)
            + b7;
        $s1 += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;

        $ptr = $ptr.add(8);
        $len -= 8;
    };
}

macro_rules! adler32_tail {
    ($s1:expr, $s2:expr, $ptr:expr, $len:expr) => {
        if $len > 0 {
            while $len >= 8 {
                adler32_chunk8!($s1, $s2, $ptr, $len);
            }
            if $len >= 4 {
                let v = ($ptr as *const u32).read_unaligned();
                let b0 = v & 0xFF;
                let b1 = (v >> 8) & 0xFF;
                let b2 = (v >> 16) & 0xFF;
                let b3 = v >> 24;

                $s2 += ($s1 << 2) + (b0 << 2) + b1.wrapping_mul(3) + (b2 << 1) + b3;
                $s1 += b0 + b1 + b2 + b3;

                $ptr = $ptr.add(4);
                $len -= 4;
            }

            match $len {
                3 => {
                    let v = ($ptr as *const u16).read_unaligned() as u32;
                    let b2 = *$ptr.add(2) as u32;
                    let b0 = v & 0xFF;
                    let b1 = v >> 8;
                    $s2 += ($s1 << 1) + $s1 + (b0 * 3) + (b1 * 2) + b2;
                    $s1 += b0 + b1 + b2;
                    #[allow(unused_assignments)]
                    {
                        $ptr = $ptr.add(3);
                        $len = 0;
                    }
                }
                2 => {
                    let v = ($ptr as *const u16).read_unaligned() as u32;
                    let b0 = v & 0xFF;
                    let b1 = v >> 8;
                    $s2 += ($s1 << 1) + (b0 * 2) + b1;
                    $s1 += b0 + b1;
                    #[allow(unused_assignments)]
                    {
                        $ptr = $ptr.add(2);
                        $len = 0;
                    }
                }
                1 => {
                    let b0 = *$ptr as u32;
                    $s2 += $s1 + b0;
                    $s1 += b0;
                    #[allow(unused_assignments)]
                    {
                        $ptr = $ptr.add(1);
                        $len = 0;
                    }
                }
                _ => {}
            }
        }
    };
}

#[target_feature(enable = "sse2")]
pub(super) unsafe fn hsum_epi32_sse2(v: __m128i) -> u32 {
    let v64 = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    let v32 = _mm_add_epi32(v64, _mm_shuffle_epi32(v64, 0xB1));
    _mm_cvtsi128_si32(v32) as u32
}

#[target_feature(enable = "sse2")]
pub(super) unsafe fn hsum_epi64_sse2(v: __m128i) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        (_mm_cvtsi128_si64(v) as u64)
            .wrapping_add(_mm_cvtsi128_si64(_mm_unpackhi_epi64(v, v)) as u64)
    }
    #[cfg(target_arch = "x86")]
    {
        let mut out = [0u64; 2];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, v);
        out[0].wrapping_add(out[1])
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn hsum_epi32_avx2(v: __m256i) -> u32 {
    let v128 = _mm_add_epi32(
        _mm256_extracti128_si256(v, 0),
        _mm256_extracti128_si256(v, 1),
    );
    hsum_epi32_sse2(v128)
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn hsum_epi32_avx2_u64(v: __m256i) -> u64 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let zero = _mm_setzero_si128();
    let sum64_lo = _mm_add_epi64(_mm_unpacklo_epi32(lo, zero), _mm_unpackhi_epi32(lo, zero));
    let sum64_hi = _mm_add_epi64(_mm_unpacklo_epi32(hi, zero), _mm_unpackhi_epi32(hi, zero));
    let sum64 = _mm_add_epi64(sum64_lo, sum64_hi);
    let sum = _mm_add_epi64(sum64, _mm_srli_si128(sum64, 8));
    #[cfg(target_arch = "x86_64")]
    {
        _mm_cvtsi128_si64(sum) as u64
    }
    #[cfg(target_arch = "x86")]
    {
        let mut out = [0u64; 2];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, sum);
        out[0]
    }
}

mod avx2;
mod avx512;
mod sse2;
mod ssse3;

#[allow(unused_imports)]
pub use self::avx2::{adler32_x86_avx2, adler32_x86_avx2_vnni};
#[allow(unused_imports)]
pub use self::avx512::{adler32_x86_avx512_bw, adler32_x86_avx512_vnni};
#[allow(unused_imports)]
pub use self::sse2::adler32_x86_sse2;
#[allow(unused_imports)]
pub use self::ssse3::adler32_x86_ssse3;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adler32::{DIVISOR, adler32_generic};

    fn run_tail(adler: u32, data: &[u8]) -> u32 {
        let mut s1 = adler & 0xFFFF;
        let mut s2 = adler >> 16;
        let mut ptr = data.as_ptr();
        let mut len = data.len();
        unsafe {
            adler32_tail!(s1, s2, ptr, len);
        }
        assert_eq!(len, 0);
        ((s2 % DIVISOR) << 16) | (s1 % DIVISOR)
    }

    #[test]
    fn test_adler32_tail_lengths_0_to_64() {
        let data: Vec<u8> = (0..128).map(|i| (i * 37 + 0xA5) as u8).collect();
        let ff = [0xFFu8; 128];
        for seed in [0u32, 1, 0xFFFF_FFFF] {
            for len in 0..=64 {
                assert_eq!(
                    run_tail(seed, &data[..len]),
                    adler32_generic(seed, &data[..len]),
                    "seed={seed:#x} len={len}"
                );
                assert_eq!(
                    run_tail(seed, &ff[..len]),
                    adler32_generic(seed, &ff[..len]),
                    "ff seed={seed:#x} len={len}"
                );
            }
        }
    }

    #[test]
    fn test_adler32_x86_kernels_all_alignments() {
        let data: Vec<u8> = (0..70_000).map(|i| (i * 31 + 17) as u8).collect();
        let ff = vec![0xFFu8; 70_000];
        let lengths = [
            0, 1, 4, 8, 12, 15, 16, 17, 20, 24, 31, 32, 33, 47, 48, 63, 64, 80, 95, 127, 128, 144,
            256, 272, 2048, 2049, 2064, 4096, 4112, 4127, 5504, 5536, 8200, 32768, 32831, 65536,
            65600,
        ];
        for seed in [0u32, 1, 0xFFFF_FFFF] {
            for (name, buf) in [("pattern", &data), ("ff", &ff)] {
                for align in [0, 1, 7, 16, 31, 32, 48, 63] {
                    for &len in &lengths {
                        let s = &buf[align..align + len];
                        let expected = adler32_generic(seed, s);
                        if is_x86_feature_detected!("sse2") {
                            assert_eq!(
                                unsafe { adler32_x86_sse2(seed, s) },
                                expected,
                                "sse2 {name} seed={seed:#x} align={align} len={len}"
                            );
                        }
                        if is_x86_feature_detected!("ssse3") {
                            assert_eq!(
                                unsafe { adler32_x86_ssse3(seed, s) },
                                expected,
                                "ssse3 {name} seed={seed:#x} align={align} len={len}"
                            );
                        }
                        if is_x86_feature_detected!("avx2") {
                            assert_eq!(
                                unsafe { adler32_x86_avx2(seed, s) },
                                expected,
                                "avx2 {name} seed={seed:#x} align={align} len={len}"
                            );
                        }
                        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni") {
                            assert_eq!(
                                unsafe { adler32_x86_avx2_vnni(seed, s) },
                                expected,
                                "avx2_vnni {name} seed={seed:#x} align={align} len={len}"
                            );
                        }
                        if is_x86_feature_detected!("avx512f")
                            && is_x86_feature_detected!("avx512bw")
                            && is_x86_feature_detected!("avx2")
                        {
                            assert_eq!(
                                unsafe { adler32_x86_avx512_bw(seed, s) },
                                expected,
                                "avx512_bw {name} seed={seed:#x} align={align} len={len}"
                            );
                        }
                        if is_x86_feature_detected!("avx512vl")
                            && is_x86_feature_detected!("avx512vnni")
                            && is_x86_feature_detected!("avx512bw")
                            && is_x86_feature_detected!("avx512f")
                            && is_x86_feature_detected!("avx2")
                        {
                            assert_eq!(
                                unsafe { adler32_x86_avx512_vnni(seed, s) },
                                expected,
                                "avx512_vnni {name} seed={seed:#x} align={align} len={len}"
                            );
                        }
                    }
                }
            }
        }
    }
}
