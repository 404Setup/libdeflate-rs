#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// Stripe size per lane for 4-way interleaved ARMv8 CRC-32 folding.
pub(crate) const ARM_CRC_STRIPE: usize = 1024;
pub(crate) const ARM_CRC_BLOCK: usize = ARM_CRC_STRIPE * 4;

const fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

const fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    let mut n = 0;
    while n < 32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
        n += 1;
    }
}

/// Exact GF(2) operator mapping a raw (non-inverted) CRC-32 state `c` to the CRC-32
/// state after feeding `ARM_CRC_STRIPE` (1024) zero bytes.
pub(crate) const CRC32_SHIFT_1024: [u32; 32] = {
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    // Operator for 1 zero bit (reflected IEEE 802.3 polynomial 0xEDB88320).
    odd[0] = 0xEDB8_8320;
    let mut row = 1u32;
    let mut n = 1;
    while n < 32 {
        odd[n] = row;
        row <<= 1;
        n += 1;
    }
    // 1024 bytes = 8192 bits = 2^13 bits.
    // Start with odd = x^1, then alternate squaring 13 times:
    // after 1: even = x^2, 2: odd = x^4, ..., 13: even = x^8192.
    let mut step = 0;
    while step < 13 {
        if step % 2 == 0 {
            gf2_matrix_square(&mut even, &odd);
        } else {
            gf2_matrix_square(&mut odd, &even);
        }
        step += 1;
    }
    even
};

/// Byte-sliced 4x256 lookup table for `shift_crc_1024`, turning the 32-step bit loop
/// into 4 table lookups and 3 XORs per stripe combine.
pub(crate) const CRC32_SHIFT_1024_T4: [[u32; 256]; 4] = {
    let mut tables = [[0u32; 256]; 4];
    let mut lane = 0;
    while lane < 4 {
        let mut b = 0;
        while b < 256 {
            let mut val = 0u32;
            let mut bit = 0;
            while bit < 8 {
                if ((b >> bit) & 1) != 0 {
                    val ^= CRC32_SHIFT_1024[lane * 8 + bit];
                }
                bit += 1;
            }
            tables[lane][b] = val;
            b += 1;
        }
        lane += 1;
    }
    tables
};

#[inline(always)]
pub(crate) fn shift_crc_1024(crc: u32) -> u32 {
    CRC32_SHIFT_1024_T4[0][(crc & 0xFF) as usize]
        ^ CRC32_SHIFT_1024_T4[1][((crc >> 8) & 0xFF) as usize]
        ^ CRC32_SHIFT_1024_T4[2][((crc >> 16) & 0xFF) as usize]
        ^ CRC32_SHIFT_1024_T4[3][(crc >> 24) as usize]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
pub unsafe fn crc32_arm(mut crc: u32, p: &[u8]) -> u32 {
    let mut ptr = p.as_ptr();
    let mut len = p.len();

    if len > 0 {
        let align = (ptr as usize) & 7;
        if align != 0 {
            let n = std::cmp::min(len, 8 - align);
            for _ in 0..n {
                crc = __crc32b(crc, *ptr);
                ptr = ptr.add(1);
                len -= 1;
            }
        }
    }

    // 4-way stripe processing breaks the serial ~3-cycle latency dependency of __crc32d.
    // `ptr` is now 8-byte aligned and ARM_CRC_STRIPE is a multiple of 8.
    while len >= ARM_CRC_BLOCK {
        let mut c0 = crc;
        let mut c1 = 0u32;
        let mut c2 = 0u32;
        let mut c3 = 0u32;

        let p0 = ptr as *const u64;
        let p1 = ptr.add(ARM_CRC_STRIPE) as *const u64;
        let p2 = ptr.add(ARM_CRC_STRIPE * 2) as *const u64;
        let p3 = ptr.add(ARM_CRC_STRIPE * 3) as *const u64;

        let mut i = 0;
        let words = ARM_CRC_STRIPE / 8;
        while i + 4 <= words {
            c0 = __crc32d(c0, u64::from_le(p0.add(i).read()));
            c1 = __crc32d(c1, u64::from_le(p1.add(i).read()));
            c2 = __crc32d(c2, u64::from_le(p2.add(i).read()));
            c3 = __crc32d(c3, u64::from_le(p3.add(i).read()));

            c0 = __crc32d(c0, u64::from_le(p0.add(i + 1).read()));
            c1 = __crc32d(c1, u64::from_le(p1.add(i + 1).read()));
            c2 = __crc32d(c2, u64::from_le(p2.add(i + 1).read()));
            c3 = __crc32d(c3, u64::from_le(p3.add(i + 1).read()));

            c0 = __crc32d(c0, u64::from_le(p0.add(i + 2).read()));
            c1 = __crc32d(c1, u64::from_le(p1.add(i + 2).read()));
            c2 = __crc32d(c2, u64::from_le(p2.add(i + 2).read()));
            c3 = __crc32d(c3, u64::from_le(p3.add(i + 2).read()));

            c0 = __crc32d(c0, u64::from_le(p0.add(i + 3).read()));
            c1 = __crc32d(c1, u64::from_le(p1.add(i + 3).read()));
            c2 = __crc32d(c2, u64::from_le(p2.add(i + 3).read()));
            c3 = __crc32d(c3, u64::from_le(p3.add(i + 3).read()));
            i += 4;
        }

        crc = shift_crc_1024(c0) ^ c1;
        crc = shift_crc_1024(crc) ^ c2;
        crc = shift_crc_1024(crc) ^ c3;

        ptr = ptr.add(ARM_CRC_BLOCK);
        len -= ARM_CRC_BLOCK;
    }

    while len >= 64 {
        let p64 = ptr as *const u64;
        crc = __crc32d(crc, u64::from_le(p64.read()));
        crc = __crc32d(crc, u64::from_le(p64.add(1).read()));
        crc = __crc32d(crc, u64::from_le(p64.add(2).read()));
        crc = __crc32d(crc, u64::from_le(p64.add(3).read()));
        crc = __crc32d(crc, u64::from_le(p64.add(4).read()));
        crc = __crc32d(crc, u64::from_le(p64.add(5).read()));
        crc = __crc32d(crc, u64::from_le(p64.add(6).read()));
        crc = __crc32d(crc, u64::from_le(p64.add(7).read()));
        ptr = ptr.add(64);
        len -= 64;
    }

    while len >= 8 {
        crc = __crc32d(crc, u64::from_le((ptr as *const u64).read()));
        ptr = ptr.add(8);
        len -= 8;
    }

    while len > 0 {
        crc = __crc32b(crc, *ptr);
        ptr = ptr.add(1);
        len -= 1;
    }

    crc
}
