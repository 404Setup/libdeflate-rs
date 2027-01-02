use std::cmp::min;

pub(crate) const DIVISOR: u32 = 65521;
/// Largest chunk length guaranteeing `u32` overflow-free Adler-32 accumulation (zlib's NMAX).
const MAX_CHUNK_LEN: usize = 5552;

/// Computes `x % 65521` exactly for any `u32` without integer division.
/// Uses `65536 ≡ 15 (mod 65521)`.
#[inline(always)]
pub(crate) fn reduce_mod_65521(mut x: u32) -> u32 {
    x = (x & 0xFFFF) + (x >> 16) * 15;
    x = (x & 0xFFFF) + (x >> 16) * 15;
    if x >= DIVISOR { x - DIVISOR } else { x }
}

/// Computes `x % 65521` exactly for any `x < (1 << 55)` without integer division.
/// Uses `65536 ≡ 15` and `65536^2 ≡ 225 (mod 65521)`.
#[inline(always)]
pub(crate) fn reduce_mod_65521_u64(x: u64) -> u32 {
    let t = (x & 0xFFFF) + ((x >> 16) & 0xFFFF) * 15 + (x >> 32) * 225;
    debug_assert!(t <= u32::MAX as u64);
    reduce_mod_65521(t as u32)
}

#[inline]
fn adler32_chunk(s1: &mut u32, s2: &mut u32, p: &[u8]) {
    let mut s1_local = *s1;
    let mut s2_local = *s2;

    let mut ptr = p.as_ptr();
    let mut len = p.len();

    while len >= 16 {
        let b0 = unsafe { *ptr as u32 };
        let b1 = unsafe { *ptr.add(1) as u32 };
        let b2 = unsafe { *ptr.add(2) as u32 };
        let b3 = unsafe { *ptr.add(3) as u32 };
        let b4 = unsafe { *ptr.add(4) as u32 };
        let b5 = unsafe { *ptr.add(5) as u32 };
        let b6 = unsafe { *ptr.add(6) as u32 };
        let b7 = unsafe { *ptr.add(7) as u32 };
        let b8 = unsafe { *ptr.add(8) as u32 };
        let b9 = unsafe { *ptr.add(9) as u32 };
        let b10 = unsafe { *ptr.add(10) as u32 };
        let b11 = unsafe { *ptr.add(11) as u32 };
        let b12 = unsafe { *ptr.add(12) as u32 };
        let b13 = unsafe { *ptr.add(13) as u32 };
        let b14 = unsafe { *ptr.add(14) as u32 };
        let b15 = unsafe { *ptr.add(15) as u32 };

        s2_local += (s1_local << 4)
            + (b0 * 16)
            + (b1 * 15)
            + (b2 * 14)
            + (b3 * 13)
            + (b4 * 12)
            + (b5 * 11)
            + (b6 * 10)
            + (b7 * 9)
            + (b8 * 8)
            + (b9 * 7)
            + (b10 * 6)
            + (b11 * 5)
            + (b12 * 4)
            + (b13 * 3)
            + (b14 * 2)
            + b15;

        s1_local +=
            b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9 + b10 + b11 + b12 + b13 + b14 + b15;

        unsafe {
            ptr = ptr.add(16);
        }
        len -= 16;
    }

    while len >= 4 {
        let b0 = unsafe { *ptr as u32 };
        let b1 = unsafe { *ptr.add(1) as u32 };
        let b2 = unsafe { *ptr.add(2) as u32 };
        let b3 = unsafe { *ptr.add(3) as u32 };

        s2_local += (s1_local << 2) + (b0 * 4) + (b1 * 3) + (b2 * 2) + b3;
        s1_local += b0 + b1 + b2 + b3;

        unsafe {
            ptr = ptr.add(4);
        }
        len -= 4;
    }

    while len > 0 {
        let b = unsafe { *ptr as u32 };
        s1_local += b;
        s2_local += s1_local;
        unsafe {
            ptr = ptr.add(1);
        }
        len -= 1;
    }

    *s1 = reduce_mod_65521(s1_local);
    *s2 = reduce_mod_65521(s2_local);
}

pub fn adler32_generic(adler: u32, mut buffer: &[u8]) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    let mut len = buffer.len();

    while len > 0 {
        let n = min(len, MAX_CHUNK_LEN);
        let (chunk, rest) = buffer.split_at(n);
        buffer = rest;
        len -= n;

        adler32_chunk(&mut s1, &mut s2, chunk);
    }

    (reduce_mod_65521(s2) << 16) | reduce_mod_65521(s1)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
mod arm;

#[cfg(target_arch = "wasm32")]
mod wasm;

#[inline]
#[allow(clippy::needless_return)]
pub fn adler32(adler: u32, slice: &[u8]) -> u32 {
    // Fast path when SIMD features are statically guaranteed (e.g. target-cpu=native).
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx512f",
        target_feature = "avx2"
    ))]
    {
        return unsafe { x86::adler32_x86_avx512_vnni(adler, slice) };
    }

    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(
            target_feature = "avx512vl",
            target_feature = "avx512vnni",
            target_feature = "avx512bw",
            target_feature = "avx512f",
            target_feature = "avx2"
        )),
        target_feature = "avx512bw",
        target_feature = "avx512f",
        target_feature = "avx2"
    ))]
    {
        return unsafe { x86::adler32_x86_avx512_bw(adler, slice) };
    }

    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512f",
            target_feature = "avx2"
        )),
        target_feature = "avx2",
        target_feature = "avxvnni"
    ))]
    {
        return unsafe { x86::adler32_x86_avx2_vnni(adler, slice) };
    }

    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512f",
            target_feature = "avx2"
        )),
        not(all(target_feature = "avx2", target_feature = "avxvnni")),
        target_feature = "avx2"
    ))]
    {
        return unsafe { x86::adler32_x86_avx2(adler, slice) };
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    {
        return unsafe { arm::adler32_arm_neon_dotprod(adler, slice) };
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::adler32_wasm_simd128(adler, slice);
    }

    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2"
        ),
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        type Adler32Fn = unsafe fn(u32, &[u8]) -> u32;
        static IMPL: std::sync::OnceLock<Adler32Fn> = std::sync::OnceLock::new();
        let func = IMPL.get_or_init(|| {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512vnni")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx2")
                {
                    return x86::adler32_x86_avx512_vnni;
                }
                if is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx2")
                {
                    return x86::adler32_x86_avx512_bw;
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni") {
                    return x86::adler32_x86_avx2_vnni;
                }
                if is_x86_feature_detected!("avx2") {
                    return x86::adler32_x86_avx2;
                }
                if is_x86_feature_detected!("ssse3") {
                    return x86::adler32_x86_ssse3;
                }
                if is_x86_feature_detected!("sse2") {
                    return x86::adler32_x86_sse2;
                }
            }

            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return arm::adler32_arm_neon_dotprod;
                }
                if std::arch::is_aarch64_feature_detected!("neon") {
                    return arm::adler32_arm_neon;
                }
            }

            adler32_generic
        });

        unsafe { func(adler, slice) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reduce_mod_65521_edge_values() {
        for x in [
            0u32,
            1,
            65520,
            65521,
            65522,
            65535,
            65536,
            131041,
            131042,
            1_048_560,
            15 * 65536 + 65535,
            16 * 65536 - 1,
            u32::MAX / 2,
            u32::MAX - 1,
            u32::MAX,
        ] {
            assert_eq!(reduce_mod_65521(x), x % DIVISOR, "x={x}");
        }
    }

    #[test]
    fn test_reduce_mod_65521_u64_edge_values() {
        for x in [
            0u64,
            1,
            65520,
            65521,
            u32::MAX as u64,
            (u32::MAX as u64) + 1,
            552_400_000_000,
            (1u64 << 40) - 1,
            (1u64 << 48) - 1,
            (1u64 << 54) - 1,
            (1u64 << 55) - 1,
        ] {
            assert_eq!(reduce_mod_65521_u64(x), (x % DIVISOR as u64) as u32, "x={x}");
        }
    }
}
