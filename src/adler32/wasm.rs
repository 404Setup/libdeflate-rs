#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::adler32::reduce_mod_65521;

/// WebAssembly SIMD128 Adler-32.
/// Block length is capped at 2048 bytes (128 * 16B) so per-byte `u16` sums stay <= 32640,
/// fitting signed `i32x4_dot_i16x8` without overflow.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn adler32_wasm_simd128(adler: u32, p: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut data = p;

    if data.len() >= 16 {
        let mult_lo = i16x8(16, 15, 14, 13, 12, 11, 10, 9);
        let mult_hi = i16x8(8, 7, 6, 5, 4, 3, 2, 1);

        while data.len() >= 16 {
            let n = data.len().min(2048) & !15;
            s2 = reduce_mod_65521(s2 + s1 * n as u32);

            let mut v_s1 = u32x4_splat(0);
            let mut v_s1_sums = u32x4_splat(0);
            let mut sum_lo = u16x8_splat(0);
            let mut sum_hi = u16x8_splat(0);

            let mut chunk_n = n;
            while chunk_n >= 64 {
                let ptr = data.as_ptr();
                let d0 = unsafe { v128_load(ptr as *const v128) };
                let d1 = unsafe { v128_load(ptr.add(16) as *const v128) };
                let d2 = unsafe { v128_load(ptr.add(32) as *const v128) };
                let d3 = unsafe { v128_load(ptr.add(48) as *const v128) };

                let lo0 = u16x8_extend_low_u8x16(d0);
                let hi0 = u16x8_extend_high_u8x16(d0);
                let lo1 = u16x8_extend_low_u8x16(d1);
                let hi1 = u16x8_extend_high_u8x16(d1);
                let lo2 = u16x8_extend_low_u8x16(d2);
                let hi2 = u16x8_extend_high_u8x16(d2);
                let lo3 = u16x8_extend_low_u8x16(d3);
                let hi3 = u16x8_extend_high_u8x16(d3);

                sum_lo = u16x8_add(
                    sum_lo,
                    u16x8_add(u16x8_add(lo0, lo1), u16x8_add(lo2, lo3)),
                );
                sum_hi = u16x8_add(
                    sum_hi,
                    u16x8_add(u16x8_add(hi0, hi1), u16x8_add(hi2, hi3)),
                );

                let t0 = u32x4_extadd_pairwise_u16x8(u16x8_add(lo0, hi0));
                let t1 = u32x4_extadd_pairwise_u16x8(u16x8_add(lo1, hi1));
                let t2 = u32x4_extadd_pairwise_u16x8(u16x8_add(lo2, hi2));
                let t3 = u32x4_extadd_pairwise_u16x8(u16x8_add(lo3, hi3));

                let t01 = u32x4_add(t0, t1);
                let inc = u32x4_add(u32x4_add(u32x4_add(t01, t01), t0), t2);
                v_s1_sums = u32x4_add(v_s1_sums, u32x4_add(u32x4_shl(v_s1, 2), inc));
                v_s1 = u32x4_add(v_s1, u32x4_add(t01, u32x4_add(t2, t3)));

                data = &data[64..];
                chunk_n -= 64;
            }

            while chunk_n >= 16 {
                let d = unsafe { v128_load(data.as_ptr() as *const v128) };
                v_s1_sums = u32x4_add(v_s1_sums, v_s1);

                let lo = u16x8_extend_low_u8x16(d);
                let hi = u16x8_extend_high_u8x16(d);
                sum_lo = u16x8_add(sum_lo, lo);
                sum_hi = u16x8_add(sum_hi, hi);

                v_s1 = u32x4_add(v_s1, u32x4_extadd_pairwise_u16x8(u16x8_add(lo, hi)));

                data = &data[16..];
                chunk_n -= 16;
            }

            let dot_lo = i32x4_dot_i16x8(sum_lo, mult_lo);
            let dot_hi = i32x4_dot_i16x8(sum_hi, mult_hi);
            let v_s2 = u32x4_add(u32x4_shl(v_s1_sums, 4), i32x4_add(dot_lo, dot_hi));

            let s1_add = u32x4_extract_lane::<0>(v_s1)
                + u32x4_extract_lane::<1>(v_s1)
                + u32x4_extract_lane::<2>(v_s1)
                + u32x4_extract_lane::<3>(v_s1);
            let s2_add = u32x4_extract_lane::<0>(v_s2)
                + u32x4_extract_lane::<1>(v_s2)
                + u32x4_extract_lane::<2>(v_s2)
                + u32x4_extract_lane::<3>(v_s2);

            s1 = reduce_mod_65521(s1 + s1_add);
            s2 = reduce_mod_65521(s2 + s2_add);
        }
    }

    for &b in data {
        s1 += b as u32;
        s2 += s1;
    }

    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}
