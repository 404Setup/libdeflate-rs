use crate::crc32_tables::{CRC32_SLICE1_TABLE, CRC32_SLICE8_TABLE};

pub fn crc32_slice1(mut crc: u32, p: &[u8]) -> u32 {
    for &b in p {
        crc = (crc >> 8) ^ CRC32_SLICE1_TABLE[(crc as u8 ^ b) as usize];
    }
    crc
}

#[inline]
pub fn crc32_slice8(mut crc: u32, p: &[u8]) -> u32 {
    let mut len = p.len();
    let mut ptr = p.as_ptr();

    while len >= 8 {
        let v = u64::from_le(unsafe { std::ptr::read_unaligned(ptr as *const u64) });
        let v1 = v as u32;
        let v2 = (v >> 32) as u32;

        let idx0 = ((crc ^ v1) as u8) as usize;
        let idx1 = (((crc ^ v1) >> 8) as u8) as usize;
        let idx2 = (((crc ^ v1) >> 16) as u8) as usize;
        let idx3 = (((crc ^ v1) >> 24) as u8) as usize;
        let idx4 = (v2 as u8) as usize;
        let idx5 = ((v2 >> 8) as u8) as usize;
        let idx6 = ((v2 >> 16) as u8) as usize;
        let idx7 = ((v2 >> 24) as u8) as usize;

        let t0 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x700 + idx0) };
        let t1 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x600 + idx1) };
        let t2 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x500 + idx2) };
        let t3 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x400 + idx3) };
        let t4 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x300 + idx4) };
        let t5 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x200 + idx5) };
        let t6 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(0x100 + idx6) };
        let t7 = unsafe { *CRC32_SLICE8_TABLE.get_unchecked(idx7) };

        crc = ((t0 ^ t1) ^ (t2 ^ t3)) ^ ((t4 ^ t5) ^ (t6 ^ t7));

        unsafe {
            ptr = ptr.add(8);
        }
        len -= 8;
    }
    if len >= 4 {
        let v = u32::from_le(unsafe { std::ptr::read_unaligned(ptr as *const u32) });
        crc ^= v;
        crc = unsafe {
            *CRC32_SLICE8_TABLE.get_unchecked(0x300 + (crc as u8) as usize)
                ^ *CRC32_SLICE8_TABLE.get_unchecked(0x200 + ((crc >> 8) as u8) as usize)
                ^ *CRC32_SLICE8_TABLE.get_unchecked(0x100 + ((crc >> 16) as u8) as usize)
                ^ *CRC32_SLICE8_TABLE.get_unchecked(((crc >> 24) as u8) as usize)
        };
        unsafe {
            ptr = ptr.add(4);
        }
        len -= 4;
    }
    if len > 0 {
        match len {
            3 => {
                let v = u16::from_le(unsafe { (ptr as *const u16).read_unaligned() }) as u32;
                let b2 = unsafe { *ptr.add(2) } as u32;
                let b0 = v & 0xFF;
                let b1 = v >> 8;

                let idx0 = (crc as u8 as u32) ^ b0;
                let idx1 = ((crc >> 8) as u8 as u32) ^ b1;
                let idx2 = ((crc >> 16) as u8 as u32) ^ b2;

                crc = unsafe {
                    (crc >> 24)
                        ^ *CRC32_SLICE8_TABLE.get_unchecked(0x200 + idx0 as usize)
                        ^ *CRC32_SLICE8_TABLE.get_unchecked(0x100 + idx1 as usize)
                        ^ *CRC32_SLICE8_TABLE.get_unchecked(idx2 as usize)
                };
            }
            2 => {
                let v = u16::from_le(unsafe { (ptr as *const u16).read_unaligned() }) as u32;
                let b0 = v & 0xFF;
                let b1 = v >> 8;

                let idx0 = (crc as u8 as u32) ^ b0;
                let idx1 = ((crc >> 8) as u8 as u32) ^ b1;

                crc = unsafe {
                    (crc >> 16)
                        ^ *CRC32_SLICE8_TABLE.get_unchecked(0x100 + idx0 as usize)
                        ^ *CRC32_SLICE8_TABLE.get_unchecked(idx1 as usize)
                };
            }
            1 => {
                let b0 = unsafe { *ptr } as u32;
                crc = unsafe {
                    (crc >> 8)
                        ^ *CRC32_SLICE8_TABLE.get_unchecked(((crc as u8 as u32) ^ b0) as usize)
                };
            }
            _ => unreachable!(),
        }
    }
    crc
}

#[cfg(any(target_arch = "aarch64", test))]
mod arm;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[inline]
#[allow(clippy::needless_return)]
pub fn crc32(crc: u32, slice: &[u8]) -> u32 {
    // Fast path when hardware CRC features are statically guaranteed (e.g. target-cpu=native).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vpclmulqdq",
        target_feature = "pclmulqdq",
        target_feature = "sse4.1"
    ))]
    {
        return unsafe { !x86::crc32_x86_vpclmulqdq_avx512_vl512(!crc, slice) };
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "vpclmulqdq",
            target_feature = "pclmulqdq",
            target_feature = "sse4.1"
        )),
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        target_feature = "pclmulqdq",
        target_feature = "sse4.1"
    ))]
    {
        return unsafe { !x86::crc32_x86_vpclmulqdq_avx2(!crc, slice) };
    }

    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "vpclmulqdq",
            target_feature = "pclmulqdq",
            target_feature = "sse4.1"
        )),
        not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            target_feature = "pclmulqdq",
            target_feature = "sse4.1"
        )),
        target_feature = "pclmulqdq",
        target_feature = "sse4.1"
    ))]
    {
        return unsafe { !x86::crc32_x86_pclmulqdq(!crc, slice) };
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        return unsafe { !arm::crc32_arm(!crc, slice) };
    }

    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "pclmulqdq",
            target_feature = "sse4.1"
        ),
        all(target_arch = "aarch64", target_feature = "crc")
    )))]
    {
        type Crc32Fn = unsafe fn(u32, &[u8]) -> u32;
        static IMPL: std::sync::OnceLock<Crc32Fn> = std::sync::OnceLock::new();
        let func = IMPL.get_or_init(|| {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("vpclmulqdq")
                    && is_x86_feature_detected!("pclmulqdq")
                    && is_x86_feature_detected!("sse4.1")
                {
                    return x86::crc32_x86_vpclmulqdq_avx512_vl512;
                }

                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("vpclmulqdq")
                    && is_x86_feature_detected!("pclmulqdq")
                    && is_x86_feature_detected!("sse4.1")
                {
                    return x86::crc32_x86_vpclmulqdq_avx2;
                }

                if is_x86_feature_detected!("pclmulqdq") && is_x86_feature_detected!("sse4.1") {
                    return x86::crc32_x86_pclmulqdq;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("crc") {
                    return arm::crc32_arm;
                }
            }
            crc32_slice8
        });

        unsafe { !func(!crc, slice) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc32_slice1_empty() {
        let buf = [];
        assert_eq!(crc32_slice1(0, &buf), 0);
        assert_eq!(crc32_slice1(0xFFFFFFFF, &buf), 0xFFFFFFFF);
    }

    #[test]
    fn test_crc32_slice1_basic() {
        let data = b"Hello, World!";
        let res = crc32_slice1(0xFFFFFFFF, data);
        assert_eq!(res ^ 0xFFFFFFFF, 0xEC4AC3D0);
    }

    #[test]
    fn test_crc32_slice1_vs_slice8() {
        for i in 0..256 {
            let data: Vec<u8> = (0..i).map(|j| (j % 255) as u8).collect();
            let r1 = crc32_slice1(0, &data);
            let r8 = crc32_slice8(0, &data);
            assert_eq!(r1, r8, "Mismatch at size {}", i);

            let r1_init = crc32_slice1(0x12345678, &data);
            let r8_init = crc32_slice8(0x12345678, &data);
            assert_eq!(r1_init, r8_init, "Mismatch with initial CRC at size {}", i);
        }
    }

    #[test]
    fn test_arm_crc32_shift_combine() {
        let zeros = [0u8; arm::ARM_CRC_STRIPE];
        for seed in [0u32, 1, 0x1234_5678, 0xDEAD_BEEF, 0xFFFF_FFFF] {
            assert_eq!(
                arm::shift_crc_1024(seed),
                crc32_slice1(seed, &zeros),
                "shift_crc_1024 mismatch for seed={seed:#x}"
            );
        }
        let data: Vec<u8> = (0..arm::ARM_CRC_BLOCK)
            .map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8)
            .collect();
        for init in [0u32, 0xFFFF_FFFF, 0x89AB_CDEF] {
            let c0 = crc32_slice8(init, &data[0..1024]);
            let c1 = crc32_slice8(0, &data[1024..2048]);
            let c2 = crc32_slice8(0, &data[2048..3072]);
            let c3 = crc32_slice8(0, &data[3072..4096]);
            let mut combined = arm::shift_crc_1024(c0) ^ c1;
            combined = arm::shift_crc_1024(combined) ^ c2;
            combined = arm::shift_crc_1024(combined) ^ c3;
            assert_eq!(combined, crc32_slice8(init, &data));
        }
    }
}
