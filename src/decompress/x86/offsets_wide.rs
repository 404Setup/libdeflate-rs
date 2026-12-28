#![allow(unsafe_op_in_unsafe_fn)]
use super::offsets_small::decompress_fill_pattern_16;
use std::arch::x86_64::*;

macro_rules! store_cycle_tail {
    ($out_next:expr, $src:expr, $copied:expr, $length:expr, [$($vec:expr),+ $(,)?]) => {{
        $(
            if $copied + 16 <= $length {
                _mm_storeu_si128($out_next.add($copied) as *mut __m128i, $vec);
                $copied += 16;
            }
        )+
        if $copied < $length {
            std::ptr::copy_nonoverlapping($src.add($copied), $out_next.add($copied), $length - $copied);
        }
    }};
}

macro_rules! store_cycle_loop_and_tail {
    ($out_next:expr, $src:expr, $copied:expr, $length:expr, $stride:expr, [$($vec:expr),+ $(,)?]) => {{
        while $copied + $stride <= $length {
            let mut off = 0usize;
            $(
                _mm_storeu_si128($out_next.add($copied + off) as *mut __m128i, $vec);
                off += 16;
            )+
            let _ = off;
            $copied += $stride;
        }
        store_cycle_tail!($out_next, $src, $copied, $length, [$($vec),+]);
    }};
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_alignr_cycle<const SHIFT: i32>(
    out_next: *mut u8,
    src: *const u8,
    length: usize,
    mut v_prev: __m128i,
) {
    let mut v_align = _mm_loadu_si128(src.add(16 - SHIFT as usize) as *const __m128i);
    let mut copied = 16;

    if SHIFT == 13 {
        while copied + 96 <= length {
            let v0 = _mm_alignr_epi8::<13>(v_prev, v_align);
            let v1 = _mm_alignr_epi8::<13>(v0, v_prev);
            let v2 = _mm_alignr_epi8::<10>(v0, v_prev);
            let v3 = _mm_alignr_epi8::<7>(v0, v_prev);
            let v4 = _mm_alignr_epi8::<4>(v0, v_prev);
            let v5 = _mm_alignr_epi8::<1>(v0, v_prev);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            v_prev = v5;
            v_align = v4;
            copied += 96;
        }
    } else if SHIFT == 11 {
        while copied + 96 <= length {
            let v0 = _mm_alignr_epi8::<11>(v_prev, v_align);
            let v1 = _mm_alignr_epi8::<11>(v0, v_prev);
            let v2 = _mm_alignr_epi8::<6>(v0, v_prev);
            let v3 = _mm_alignr_epi8::<1>(v0, v_prev);
            let v4 = _mm_alignr_epi8::<1>(v1, v0);
            let v5 = _mm_alignr_epi8::<1>(v2, v1);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            v_prev = v5;
            v_align = v4;
            copied += 96;
        }
    } else if SHIFT == 10 {
        while copied + 96 <= length {
            let v0 = _mm_alignr_epi8::<10>(v_prev, v_align);
            let v1 = _mm_alignr_epi8::<10>(v0, v_prev);
            let v2 = _mm_alignr_epi8::<4>(v0, v_prev);
            let v3 = _mm_alignr_epi8::<14>(v_prev, v_align);
            let v4 = _mm_alignr_epi8::<14>(v0, v_prev);
            let v5 = _mm_alignr_epi8::<8>(v0, v_prev);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            v_prev = v5;
            v_align = v4;
            copied += 96;
        }
    } else if SHIFT == 9 {
        while copied + 96 <= length {
            let v0 = _mm_alignr_epi8::<9>(v_prev, v_align);
            let v1 = _mm_alignr_epi8::<2>(v_prev, v_align);
            let v3 = _mm_alignr_epi8::<11>(v_prev, v_align);
            let v4 = _mm_alignr_epi8::<4>(v_prev, v_align);
            let v2 = _mm_alignr_epi8::<2>(v0, v_prev);
            let v5 = _mm_alignr_epi8::<4>(v0, v_prev);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            v_prev = v5;
            v_align = v4;
            copied += 96;
        }
    } else if SHIFT == 7 {
        while copied + 96 <= length {
            let v0 = _mm_alignr_epi8::<7>(v_prev, v_align);
            let v1 = _mm_alignr_epi8::<7>(v0, v_prev);
            let v2 = _mm_alignr_epi8::<14>(v_prev, v_align);
            let v3 = _mm_alignr_epi8::<14>(v0, v_prev);
            let v4 = _mm_alignr_epi8::<14>(v1, v0);
            let v5 = _mm_alignr_epi8::<14>(v2, v1);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            v_prev = v5;
            v_align = v4;
            copied += 96;
        }
    } else if SHIFT == 6 {
        while copied + 96 <= length {
            let v0 = _mm_alignr_epi8::<6>(v_prev, v_align);
            let v1 = _mm_alignr_epi8::<6>(v0, v_prev);
            let v2 = _mm_alignr_epi8::<12>(v_prev, v_align);
            let v3 = _mm_alignr_epi8::<12>(v0, v_prev);
            let v4 = _mm_alignr_epi8::<12>(v1, v0);
            let v5 = _mm_alignr_epi8::<8>(v_prev, v_align);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            v_prev = v5;
            v_align = v4;
            copied += 96;
        }
    } else {
        while copied + 128 <= length {
            let v0 = _mm_alignr_epi8::<SHIFT>(v_prev, v_align);
            _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
            let v1 = _mm_alignr_epi8::<SHIFT>(v0, v_prev);
            _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
            let v2 = _mm_alignr_epi8::<SHIFT>(v1, v0);
            _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
            let v3 = _mm_alignr_epi8::<SHIFT>(v2, v1);
            _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
            let v4 = _mm_alignr_epi8::<SHIFT>(v3, v2);
            _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v4);
            let v5 = _mm_alignr_epi8::<SHIFT>(v4, v3);
            _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v5);
            let v6 = _mm_alignr_epi8::<SHIFT>(v5, v4);
            _mm_storeu_si128(out_next.add(copied + 96) as *mut __m128i, v6);
            let v7 = _mm_alignr_epi8::<SHIFT>(v6, v5);
            _mm_storeu_si128(out_next.add(copied + 112) as *mut __m128i, v7);
            v_align = v6;
            v_prev = v7;
            copied += 128;
        }
    }

    while copied + 64 <= length {
        let v0 = _mm_alignr_epi8::<SHIFT>(v_prev, v_align);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v0);
        let v1 = _mm_alignr_epi8::<SHIFT>(v0, v_prev);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v1);
        let v2 = _mm_alignr_epi8::<SHIFT>(v1, v0);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v2);
        let v3 = _mm_alignr_epi8::<SHIFT>(v2, v1);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v3);
        v_align = v2;
        v_prev = v3;
        copied += 64;
    }

    while copied + 16 <= length {
        let v_next = _mm_alignr_epi8::<SHIFT>(v_prev, v_align);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v_next);
        v_align = v_prev;
        v_prev = v_next;
        copied += 16;
    }

    if copied < length {
        std::ptr::copy_nonoverlapping(src.add(copied), out_next.add(copied), length - copied);
    }
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_cycle3<const SHIFT: i32>(
    out_next: *mut u8,
    src: *const u8,
    mut v0: __m128i,
    length: usize,
) {
    let mut v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v_tail = _mm_loadu_si128(src.add((32 - SHIFT) as usize) as *const __m128i);
    let mut v2 = _mm_alignr_epi8::<SHIFT>(v0, v_tail);
    let mut copied = 16;

    while copied + 96 <= length {
        let next_v0 = _mm_alignr_epi8::<SHIFT>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<SHIFT>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<SHIFT>(next_v0, v2);
        let next_v3 = _mm_alignr_epi8::<SHIFT>(next_v1, next_v0);
        let next_v4 = _mm_alignr_epi8::<SHIFT>(next_v2, next_v1);
        let next_v5 = _mm_alignr_epi8::<SHIFT>(next_v3, next_v2);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, next_v0);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, next_v1);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, next_v2);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, next_v3);
        v0 = next_v3;
        v1 = next_v4;
        v2 = next_v5;
        copied += 96;
    }

    while copied + 48 <= length {
        let next_v0 = _mm_alignr_epi8::<SHIFT>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<SHIFT>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<SHIFT>(next_v0, v2);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, next_v0);
        v0 = next_v0;
        v1 = next_v1;
        v2 = next_v2;
        copied += 48;
    }

    store_cycle_tail!(out_next, src, copied, length, [v1, v2]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_cycle3_step<const BASE: usize, const SHIFT: i32>(
    out_next: *mut u8,
    src: *const u8,
    mut v0: __m128i,
    length: usize,
) {
    let mut v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v_tail = _mm_loadu_si128(src.add(BASE) as *const __m128i);
    let mut v2 = _mm_alignr_epi8::<SHIFT>(v0, v_tail);
    let mut copied = 16;

    while copied + 96 <= length {
        let next_v0 = _mm_alignr_epi8::<SHIFT>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<SHIFT>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<SHIFT>(next_v0, v2);
        let next_v3 = _mm_alignr_epi8::<SHIFT>(next_v1, next_v0);
        let next_v4 = _mm_alignr_epi8::<SHIFT>(next_v2, next_v1);
        let next_v5 = _mm_alignr_epi8::<SHIFT>(next_v3, next_v2);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, next_v0);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, next_v1);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, next_v2);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, next_v3);
        v0 = next_v3;
        v1 = next_v4;
        v2 = next_v5;
        copied += 96;
    }

    if copied + 48 <= length {
        let next_v0 = _mm_alignr_epi8::<SHIFT>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<SHIFT>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<SHIFT>(next_v0, v2);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, next_v0);
        v1 = next_v1;
        v2 = next_v2;
        copied += 48;
    }

    store_cycle_tail!(out_next, src, copied, length, [v1, v2]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_cycle4<const SHIFT: i32>(
    out_next: *mut u8,
    src: *const u8,
    mut v0: __m128i,
    length: usize,
) {
    let mut v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let mut v2 = _mm_loadu_si128(src.add(32) as *const __m128i);
    let v_tail = _mm_loadu_si128(src.add((48 - SHIFT) as usize) as *const __m128i);
    let mut v3 = _mm_alignr_epi8::<SHIFT>(v0, v_tail);
    let mut copied = 16;

    while copied + 64 <= length {
        let next_v0 = _mm_alignr_epi8::<SHIFT>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<SHIFT>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<SHIFT>(v3, v2);
        let next_v3 = _mm_alignr_epi8::<SHIFT>(next_v0, v3);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v3);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, next_v0);
        v0 = next_v0;
        v1 = next_v1;
        v2 = next_v2;
        v3 = next_v3;
        copied += 64;
    }

    store_cycle_tail!(out_next, src, copied, length, [v1, v2, v3]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_17(out_next: *mut u8, src: *const u8, mut v0: __m128i, length: usize) {
    let v_align = _mm_loadu_si128(src.add(1) as *const __m128i);
    let mut v1 = _mm_alignr_epi8::<15>(v0, v_align);
    let mut v2 = _mm_alignr_epi8::<15>(v1, v0);
    let mut copied = 16;

    while copied + 96 <= length {
        let next_v0 = _mm_alignr_epi8::<14>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<14>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<14>(next_v0, v2);
        let next_v3 = _mm_alignr_epi8::<14>(next_v1, next_v0);
        let next_v4 = _mm_alignr_epi8::<14>(next_v2, next_v1);
        let next_v5 = _mm_alignr_epi8::<14>(next_v3, next_v2);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, next_v0);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, next_v1);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, next_v2);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, next_v3);
        v0 = next_v3;
        v1 = next_v4;
        v2 = next_v5;
        copied += 96;
    }

    if copied + 48 <= length {
        let next_v0 = _mm_alignr_epi8::<14>(v1, v0);
        let next_v1 = _mm_alignr_epi8::<14>(v2, v1);
        let next_v2 = _mm_alignr_epi8::<14>(next_v0, v2);
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, next_v0);
        v1 = next_v1;
        v2 = next_v2;
        copied += 48;
    }

    store_cycle_tail!(out_next, src, copied, length, [v1, v2]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_18(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v_align = _mm_loadu_si128(src.add(2) as *const __m128i);
    let v1 = _mm_alignr_epi8::<14>(v0, v_align);
    let v2 = _mm_alignr_epi8::<14>(v1, v0);
    let v3 = _mm_alignr_epi8::<12>(v1, v0);
    let v4 = _mm_alignr_epi8::<10>(v1, v0);
    let v5 = _mm_alignr_epi8::<8>(v1, v0);
    let v6 = _mm_alignr_epi8::<6>(v1, v0);
    let v7 = _mm_alignr_epi8::<4>(v1, v0);
    let v8 = _mm_alignr_epi8::<2>(v1, v0);
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        144,
        [v1, v2, v3, v4, v5, v6, v7, v8, v0]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_20(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v_align = _mm_loadu_si128(src.add(4) as *const __m128i);
    let v1 = _mm_alignr_epi8::<12>(v0, v_align);
    let v2 = _mm_alignr_epi8::<12>(v1, v0);
    let v3 = _mm_alignr_epi8::<8>(v1, v0);
    let v4 = _mm_alignr_epi8::<4>(v1, v0);
    let mut copied = 16;
    store_cycle_loop_and_tail!(out_next, src, copied, length, 80, [v1, v2, v3, v4, v0]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_24(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    // Load strictly initialized src[8..24] instead of src[16..32].
    let v_align = _mm_loadu_si128(src.add(8) as *const __m128i);
    let v1 = _mm_alignr_epi8::<8>(v0, v_align);
    let v2 = v_align;
    let mut copied = 16;
    while copied + 96 <= length {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v0);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v0);
        copied += 96;
    }
    store_cycle_loop_and_tail!(out_next, src, copied, length, 48, [v1, v2, v0]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_28(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v_align = _mm_loadu_si128(src.add(12) as *const __m128i);
    let v1 = _mm_alignr_epi8::<4>(v0, v_align);
    let v3 = _mm_alignr_epi8::<8>(v0, v_align);
    let v5 = _mm_alignr_epi8::<12>(v0, v_align);
    let v6 = _mm_blend_epi16::<0xFC>(_mm_srli_si128::<12>(v0), v_align);
    let v2 = _mm_blend_epi16::<0xC0>(_mm_srli_si128::<4>(v0), _mm_slli_si128::<8>(v_align));
    let v4 = _mm_blend_epi16::<0xF0>(_mm_srli_si128::<8>(v0), _mm_slli_si128::<4>(v_align));
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        112,
        [v1, v2, v3, v4, v5, v6, v0]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_30(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v_align = _mm_loadu_si128(src.add(14) as *const __m128i);
    let v1 = _mm_alignr_epi8::<2>(v0, v_align);
    let v0_sh = _mm_srli_si128::<2>(v0);
    let v2 = _mm_alignr_epi8::<2>(v1, v0);
    let v3 = _mm_alignr_epi8::<2>(v0_sh, v1);
    let v4 = _mm_alignr_epi8::<4>(v1, v0);
    let v5 = _mm_alignr_epi8::<4>(v0_sh, v1);
    let v6 = _mm_alignr_epi8::<6>(v1, v0);
    let v7 = _mm_alignr_epi8::<6>(v0_sh, v1);
    let v8 = _mm_alignr_epi8::<8>(v1, v0);
    let v9 = _mm_alignr_epi8::<8>(v0_sh, v1);
    let v10 = _mm_alignr_epi8::<10>(v1, v0);
    let v11 = _mm_alignr_epi8::<10>(v0_sh, v1);
    let v12 = _mm_alignr_epi8::<12>(v1, v0);
    let v13 = _mm_alignr_epi8::<12>(v0_sh, v1);
    let v14 = v_align;
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        240,
        [
            v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v0
        ]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_32(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let mut copied = 16;
    while copied + 64 <= length {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v0);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v0);
        copied += 64;
    }
    store_cycle_loop_and_tail!(out_next, src, copied, length, 32, [v1, v0]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_36(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v_part = _mm_loadu_si128(src.add(20) as *const __m128i);
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v2 = _mm_alignr_epi8::<12>(v0, v_part);
    let v3 = _mm_alignr_epi8::<12>(v1, v0);
    let v4 = _mm_alignr_epi8::<8>(v0, v_part);
    let v5 = _mm_alignr_epi8::<8>(v1, v0);
    let v6 = _mm_alignr_epi8::<4>(v0, v_part);
    let v7 = _mm_alignr_epi8::<4>(v1, v0);
    let v8 = v_part;
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        144,
        [v1, v2, v3, v4, v5, v6, v7, v8, v0]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_40(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v4 = _mm_loadu_si128(src.add(24) as *const __m128i);
    let v2 = _mm_alignr_epi8::<8>(v0, v4);
    let v3 = _mm_alignr_epi8::<8>(v1, v0);
    let mut copied = 16;
    store_cycle_loop_and_tail!(out_next, src, copied, length, 80, [v1, v2, v3, v4, v0]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_44(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v_end = _mm_loadu_si128(src.add(28) as *const __m128i);
    let v_end_sh = _mm_srli_si128::<4>(v_end);
    let v2 = _mm_alignr_epi8::<4>(v0, v_end);
    let v3 = _mm_alignr_epi8::<4>(v1, v0);
    let v4 = _mm_alignr_epi8::<4>(v_end_sh, v1);
    let v5 = _mm_alignr_epi8::<8>(v0, v_end);
    let v6 = _mm_alignr_epi8::<8>(v1, v0);
    let v7 = _mm_alignr_epi8::<8>(v_end_sh, v1);
    let v8 = _mm_alignr_epi8::<12>(v0, v_end);
    let v9 = _mm_alignr_epi8::<12>(v1, v0);
    let v10 = v_end;
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        176,
        [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v0]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_48(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v2 = _mm_loadu_si128(src.add(32) as *const __m128i);
    let mut copied = 16;
    while copied + 96 <= length {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v0);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v0);
        copied += 96;
    }
    store_cycle_loop_and_tail!(out_next, src, copied, length, 48, [v1, v2, v0]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_52(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v2 = _mm_loadu_si128(src.add(32) as *const __m128i);
    let v_tail = _mm_loadu_si128(src.add(36) as *const __m128i);
    let v3 = _mm_alignr_epi8::<12>(v0, v_tail);
    let v4 = _mm_alignr_epi8::<12>(v1, v0);
    let v5 = _mm_alignr_epi8::<12>(v2, v1);
    let v6 = _mm_alignr_epi8::<12>(v3, v2);
    let v7 = _mm_alignr_epi8::<12>(v4, v3);
    let v8 = _mm_alignr_epi8::<12>(v5, v4);
    let v9 = _mm_alignr_epi8::<12>(v6, v5);
    let v10 = _mm_alignr_epi8::<12>(v7, v6);
    let v11 = _mm_alignr_epi8::<12>(v8, v7);
    let v12 = _mm_alignr_epi8::<12>(v9, v8);
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        208,
        [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v0]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_56(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v2 = _mm_loadu_si128(src.add(32) as *const __m128i);
    let v3_low = _mm_loadl_epi64(src.add(48) as *const __m128i);
    let v3 = _mm_unpacklo_epi64(v3_low, v0);
    let v4 = _mm_alignr_epi8::<8>(v1, v0);
    let v5 = _mm_alignr_epi8::<8>(v2, v1);
    let v6 = _mm_alignr_epi8::<8>(v3, v2);
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        112,
        [v1, v2, v3, v4, v5, v6, v0]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_60(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v2 = _mm_loadu_si128(src.add(32) as *const __m128i);
    let v_safe = _mm_loadu_si128(src.add(44) as *const __m128i);
    let v3 = _mm_alignr_epi8::<4>(v0, v_safe);
    let v4 = _mm_alignr_epi8::<4>(v1, v0);
    let v5 = _mm_alignr_epi8::<4>(v2, v1);
    let v6 = _mm_alignr_epi8::<4>(v3, v2);
    let v7 = _mm_alignr_epi8::<4>(v4, v3);
    let v8 = _mm_alignr_epi8::<4>(v5, v4);
    let v9 = _mm_alignr_epi8::<4>(v6, v5);
    let v10 = _mm_alignr_epi8::<4>(v7, v6);
    let v11 = _mm_alignr_epi8::<4>(v8, v7);
    let v12 = _mm_alignr_epi8::<4>(v9, v8);
    let v13 = _mm_alignr_epi8::<4>(v10, v9);
    let v14 = _mm_alignr_epi8::<4>(v11, v10);
    let mut copied = 16;
    store_cycle_loop_and_tail!(
        out_next,
        src,
        copied,
        length,
        240,
        [
            v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v0
        ]
    );
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn decompress_offset_64(out_next: *mut u8, src: *const u8, v0: __m128i, length: usize) {
    let v1 = _mm_loadu_si128(src.add(16) as *const __m128i);
    let v2 = _mm_loadu_si128(src.add(32) as *const __m128i);
    let v3 = _mm_loadu_si128(src.add(48) as *const __m128i);
    let mut copied = 16;
    while copied + 128 <= length {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v3);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v0);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v1);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v2);
        _mm_storeu_si128(out_next.add(copied + 96) as *mut __m128i, v3);
        _mm_storeu_si128(out_next.add(copied + 112) as *mut __m128i, v0);
        copied += 128;
    }
    store_cycle_loop_and_tail!(out_next, src, copied, length, 64, [v1, v2, v3, v0]);
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
pub(super) unsafe fn copy_match_offset_ge_16(
    out_next: *mut u8,
    src: *const u8,
    v: __m128i,
    offset: usize,
    length: usize,
) {
    match offset {
        16 => decompress_fill_pattern_16(out_next, v, src, length),
        17 => decompress_offset_17(out_next, src, v, length),
        18 => decompress_offset_18(out_next, src, v, length),
        19 => decompress_offset_alignr_cycle::<13>(out_next, src, length, v),
        20 => decompress_offset_20(out_next, src, v, length),
        21 => decompress_offset_alignr_cycle::<11>(out_next, src, length, v),
        22 => decompress_offset_alignr_cycle::<10>(out_next, src, length, v),
        23 => decompress_offset_alignr_cycle::<9>(out_next, src, length, v),
        24 => decompress_offset_24(out_next, src, v, length),
        25 => decompress_offset_alignr_cycle::<7>(out_next, src, length, v),
        26 => decompress_offset_alignr_cycle::<6>(out_next, src, length, v),
        27 => decompress_offset_alignr_cycle::<5>(out_next, src, length, v),
        28 => decompress_offset_28(out_next, src, v, length),
        29 => decompress_offset_alignr_cycle::<3>(out_next, src, length, v),
        30 => decompress_offset_30(out_next, src, v, length),
        31 => decompress_offset_alignr_cycle::<1>(out_next, src, length, v),
        32 => decompress_offset_32(out_next, src, v, length),
        33 => decompress_offset_cycle3::<15>(out_next, src, v, length),
        34 => decompress_offset_cycle3::<14>(out_next, src, v, length),
        35 => decompress_offset_cycle3::<13>(out_next, src, v, length),
        36 => decompress_offset_36(out_next, src, v, length),
        37 => decompress_offset_cycle3::<11>(out_next, src, v, length),
        38 => decompress_offset_cycle3::<10>(out_next, src, v, length),
        39 => decompress_offset_cycle3::<9>(out_next, src, v, length),
        40 => decompress_offset_40(out_next, src, v, length),
        41 => decompress_offset_cycle3::<7>(out_next, src, v, length),
        42 => decompress_offset_cycle3_step::<26, 6>(out_next, src, v, length),
        43 => decompress_offset_cycle3::<5>(out_next, src, v, length),
        44 => decompress_offset_44(out_next, src, v, length),
        45 => decompress_offset_cycle3::<3>(out_next, src, v, length),
        46 => decompress_offset_cycle3::<2>(out_next, src, v, length),
        47 => decompress_offset_cycle3::<1>(out_next, src, v, length),
        48 => decompress_offset_48(out_next, src, v, length),
        49 => decompress_offset_cycle4::<15>(out_next, src, v, length),
        50 => decompress_offset_cycle4::<14>(out_next, src, v, length),
        51 => decompress_offset_cycle4::<13>(out_next, src, v, length),
        52 => decompress_offset_52(out_next, src, v, length),
        53 => decompress_offset_cycle4::<11>(out_next, src, v, length),
        54 => decompress_offset_cycle4::<10>(out_next, src, v, length),
        55 => decompress_offset_cycle4::<9>(out_next, src, v, length),
        56 => decompress_offset_56(out_next, src, v, length),
        57 => decompress_offset_cycle4::<7>(out_next, src, v, length),
        58 => decompress_offset_cycle4::<6>(out_next, src, v, length),
        59 => decompress_offset_cycle4::<5>(out_next, src, v, length),
        60 => decompress_offset_60(out_next, src, v, length),
        61 => decompress_offset_cycle4::<3>(out_next, src, v, length),
        62 => decompress_offset_cycle4::<2>(out_next, src, v, length),
        63 => decompress_offset_cycle4::<1>(out_next, src, v, length),
        64 => decompress_offset_64(out_next, src, v, length),
        _ => {
            // offset > 64 and length > offset (>= 66), so bytes 0..16 are already copied
            // and every 32-byte chunk (plus the final 32-byte tail) reads strictly written bytes.
            #[cfg(target_feature = "avx2")]
            {
                let mut i = 16;
                while i + 32 < length {
                    let chunk = _mm256_loadu_si256(src.add(i) as *const __m256i);
                    _mm256_storeu_si256(out_next.add(i) as *mut __m256i, chunk);
                    i += 32;
                }
                let tail = _mm256_loadu_si256(src.add(length - 32) as *const __m256i);
                _mm256_storeu_si256(out_next.add(length - 32) as *mut __m256i, tail);
            }
            #[cfg(not(target_feature = "avx2"))]
            {
                let mut i = 16;
                while i + 16 < length {
                    let chunk = _mm_loadu_si128(src.add(i) as *const __m128i);
                    _mm_storeu_si128(out_next.add(i) as *mut __m128i, chunk);
                    i += 16;
                }
                let tail = _mm_loadu_si128(src.add(length - 16) as *const __m128i);
                _mm_storeu_si128(out_next.add(length - 16) as *mut __m128i, tail);
            }
        }
    }
}
