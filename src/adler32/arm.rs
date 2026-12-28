#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use crate::adler32::{reduce_mod_65521, reduce_mod_65521_u64};

#[cfg(target_arch = "aarch64")]
const MULTS_U16: [u16; 64] = [
    64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41,
    40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
];

#[cfg(target_arch = "aarch64")]
const MULTS_U8: [u8; 64] = [
    64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41,
    40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
];

/// Processes trailing 16-byte chunks using NEON to avoid byte-by-byte loops on 16..63B tails.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn adler32_neon_tail16(mut s1: u32, mut s2: u32, mut data: &[u8]) -> (u32, u32, &[u8]) {
    let w_lo = vld1q_u16(MULTS_U16.as_ptr().add(48)); // 16..=9
    let w_hi = vld1q_u16(MULTS_U16.as_ptr().add(56)); // 8..=1
    while data.len() >= 16 {
        let d = vld1q_u8(data.as_ptr());
        let lo = vmovl_u8(vget_low_u8(d));
        let hi = vmovl_u8(vget_high_u8(d));
        let sum_u = vaddvq_u16(vaddq_u16(lo, hi)) as u32;
        let dot_lo = vmull_u16(vget_low_u16(lo), vget_low_u16(w_lo));
        let dot_lo = vmlal_high_u16(dot_lo, lo, w_lo);
        let dot_hi = vmull_u16(vget_low_u16(hi), vget_low_u16(w_hi));
        let dot_hi = vmlal_high_u16(dot_hi, hi, w_hi);
        let sum_p = vaddvq_u32(vaddq_u32(dot_lo, dot_hi));
        s2 = reduce_mod_65521(s2 + s1 * 16 + sum_p);
        s1 = reduce_mod_65521(s1 + sum_u);
        data = &data[16..];
    }
    (s1, s2, data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn adler32_arm_neon(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut data = p;

    if data.len() >= 64 {
        let mults_v = [
            vld1q_u16(MULTS_U16.as_ptr()),
            vld1q_u16(MULTS_U16.as_ptr().add(8)),
            vld1q_u16(MULTS_U16.as_ptr().add(16)),
            vld1q_u16(MULTS_U16.as_ptr().add(24)),
            vld1q_u16(MULTS_U16.as_ptr().add(32)),
            vld1q_u16(MULTS_U16.as_ptr().add(40)),
            vld1q_u16(MULTS_U16.as_ptr().add(48)),
            vld1q_u16(MULTS_U16.as_ptr().add(56)),
        ];

        while data.len() >= 64 {
            let n = std::cmp::min(data.len(), 5504) & !63;

            s2 = reduce_mod_65521(s2 + s1 * n as u32);

            let mut v_s1 = vdupq_n_u32(0);
            let mut v_s2 = vdupq_n_u32(0);
            let mut v_byte_sums = [vdupq_n_u16(0); 8];

            let mut chunk_n = n;
            while chunk_n >= 64 {
                let data_a = vld1q_u8(data.as_ptr());
                let data_b = vld1q_u8(data.as_ptr().add(16));
                let data_c = vld1q_u8(data.as_ptr().add(32));
                let data_d = vld1q_u8(data.as_ptr().add(48));

                v_s2 = vaddq_u32(v_s2, v_s1);

                // Break dependency chain for v_s1 accumulation with two parallel pairwise chains.
                let tmp_a = vpaddlq_u8(data_a);
                let tmp_c = vpaddlq_u8(data_c);
                let tmp_ab = vpadalq_u8(tmp_a, data_b);
                let tmp_cd = vpadalq_u8(tmp_c, data_d);
                let tmp = vaddq_u16(tmp_ab, tmp_cd);

                v_byte_sums[0] = vaddw_u8(v_byte_sums[0], vget_low_u8(data_a));
                v_byte_sums[1] = vaddw_u8(v_byte_sums[1], vget_high_u8(data_a));
                v_byte_sums[2] = vaddw_u8(v_byte_sums[2], vget_low_u8(data_b));
                v_byte_sums[3] = vaddw_u8(v_byte_sums[3], vget_high_u8(data_b));
                v_byte_sums[4] = vaddw_u8(v_byte_sums[4], vget_low_u8(data_c));
                v_byte_sums[5] = vaddw_u8(v_byte_sums[5], vget_high_u8(data_c));
                v_byte_sums[6] = vaddw_u8(v_byte_sums[6], vget_low_u8(data_d));
                v_byte_sums[7] = vaddw_u8(v_byte_sums[7], vget_high_u8(data_d));

                v_s1 = vpadalq_u16(v_s1, tmp);

                data = &data[64..];
                chunk_n -= 64;
            }

            v_s2 = vshlq_n_u32(v_s2, 6);
            for i in 0..8 {
                v_s2 = vmlal_u16(v_s2, vget_low_u16(v_byte_sums[i]), vget_low_u16(mults_v[i]));
                v_s2 = vmlal_high_u16(v_s2, v_byte_sums[i], mults_v[i]);
            }

            s1 = reduce_mod_65521(s1 + vaddvq_u32(v_s1));
            s2 = reduce_mod_65521(s2 + vaddvq_u32(v_s2));
        }
    }

    if data.len() >= 16 {
        (s1, s2, data) = adler32_neon_tail16(s1, s2, data);
    }

    for &b in data {
        s1 += b as u32;
        s2 += s1;
    }

    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn adler32_arm_neon_dotprod(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut data = p;

    if data.len() >= 64 {
        let mults_v = [
            vld1q_u8(MULTS_U8.as_ptr()),
            vld1q_u8(MULTS_U8.as_ptr().add(16)),
            vld1q_u8(MULTS_U8.as_ptr().add(32)),
            vld1q_u8(MULTS_U8.as_ptr().add(48)),
        ];
        let ones = vdupq_n_u8(1);

        while data.len() >= 64 {
            // 32768 B = 512 * 64B: per-vector v_s1_sums <= 133.4M (sum of 4 <= 533.7M << u32::MAX),
            // v_s2 <= 32.6M (sum of 4 <= 130.6M << u32::MAX). Shift by 6 happens in u64 after hsum.
            let n = std::cmp::min(data.len(), 32768) & !63;

            let mut v_s1_a = vdupq_n_u32(0);
            let mut v_s1_b = vdupq_n_u32(0);
            let mut v_s1_c = vdupq_n_u32(0);
            let mut v_s1_d = vdupq_n_u32(0);
            let mut v_s2_a = vdupq_n_u32(0);
            let mut v_s2_b = vdupq_n_u32(0);
            let mut v_s2_c = vdupq_n_u32(0);
            let mut v_s2_d = vdupq_n_u32(0);
            let mut v_s1_sums_a = vdupq_n_u32(0);
            let mut v_s1_sums_b = vdupq_n_u32(0);
            let mut v_s1_sums_c = vdupq_n_u32(0);
            let mut v_s1_sums_d = vdupq_n_u32(0);

            let mut chunk_n = n;
            while chunk_n >= 64 {
                let data_a = vld1q_u8(data.as_ptr());
                let data_b = vld1q_u8(data.as_ptr().add(16));
                let data_c = vld1q_u8(data.as_ptr().add(32));
                let data_d = vld1q_u8(data.as_ptr().add(48));

                v_s1_sums_a = vaddq_u32(v_s1_sums_a, v_s1_a);
                v_s1_a = vdotq_u32(v_s1_a, data_a, ones);
                v_s2_a = vdotq_u32(v_s2_a, data_a, mults_v[0]);

                v_s1_sums_b = vaddq_u32(v_s1_sums_b, v_s1_b);
                v_s1_b = vdotq_u32(v_s1_b, data_b, ones);
                v_s2_b = vdotq_u32(v_s2_b, data_b, mults_v[1]);

                v_s1_sums_c = vaddq_u32(v_s1_sums_c, v_s1_c);
                v_s1_c = vdotq_u32(v_s1_c, data_c, ones);
                v_s2_c = vdotq_u32(v_s2_c, data_c, mults_v[2]);

                v_s1_sums_d = vaddq_u32(v_s1_sums_d, v_s1_d);
                v_s1_d = vdotq_u32(v_s1_d, data_d, ones);
                v_s2_d = vdotq_u32(v_s2_d, data_d, mults_v[3]);

                data = &data[64..];
                chunk_n -= 64;
            }

            let v_s1 = vaddq_u32(vaddq_u32(v_s1_a, v_s1_b), vaddq_u32(v_s1_c, v_s1_d));
            let v_s2 = vaddq_u32(vaddq_u32(v_s2_a, v_s2_b), vaddq_u32(v_s2_c, v_s2_d));
            let v_s1_sums = vaddq_u32(
                vaddq_u32(v_s1_sums_a, v_s1_sums_b),
                vaddq_u32(v_s1_sums_c, v_s1_sums_d),
            );

            let s1_add = vaddvq_u32(v_s1) as u64;
            let s2_add = (vaddvq_u32(v_s2) as u64) + ((vaddvq_u32(v_s1_sums) as u64) << 6);

            s2 = reduce_mod_65521_u64(s2 as u64 + s1 as u64 * n as u64 + s2_add);
            s1 = reduce_mod_65521_u64(s1 as u64 + s1_add);
        }
    }

    if data.len() >= 16 {
        (s1, s2, data) = adler32_neon_tail16(s1, s2, data);
    }

    for &b in data {
        s1 += b as u32;
        s2 += s1;
    }

    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
