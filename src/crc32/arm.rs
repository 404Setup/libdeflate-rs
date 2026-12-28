#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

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

    while len >= 64 {
        let p64 = ptr as *const u64;
        crc = __crc32d(crc, *p64);
        crc = __crc32d(crc, *p64.add(1));
        crc = __crc32d(crc, *p64.add(2));
        crc = __crc32d(crc, *p64.add(3));
        crc = __crc32d(crc, *p64.add(4));
        crc = __crc32d(crc, *p64.add(5));
        crc = __crc32d(crc, *p64.add(6));
        crc = __crc32d(crc, *p64.add(7));
        ptr = ptr.add(64);
        len -= 64;
    }

    while len >= 8 {
        crc = __crc32d(crc, *(ptr as *const u64));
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
