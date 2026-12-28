#![allow(unsafe_op_in_unsafe_fn)]
use std::arch::x86_64::*;

/// Reads strictly `offset` initialized bytes (for `offset` in `3, 5, 6, 7`) into the low
/// bytes of an `__m128i`, avoiding uninitialized reads past `src + offset`.
#[inline(always)]
unsafe fn load_init_lt8(src: *const u8, offset: usize) -> __m128i {
    let val = match offset {
        3 => {
            let w = (src as *const u16).read_unaligned() as u64;
            let b = *src.add(2) as u64;
            w | (b << 16)
        }
        5 => {
            let d = (src as *const u32).read_unaligned() as u64;
            let b = *src.add(4) as u64;
            d | (b << 32)
        }
        6 => {
            let d = (src as *const u32).read_unaligned() as u64;
            let w = (src.add(4) as *const u16).read_unaligned() as u64;
            d | (w << 32)
        }
        7 => {
            let d = (src as *const u32).read_unaligned() as u64;
            let w = (src.add(4) as *const u16).read_unaligned() as u64;
            let b = *src.add(6) as u64;
            d | (w << 32) | (b << 48)
        }
        _ => unreachable!(),
    };
    _mm_cvtsi64_si128(val as i64)
}

/// Reads strictly `offset` initialized bytes (for `offset` in `9..=15`) using two
/// overlapping 8-byte loads: `[0..8]` in low lane and `[offset-8..offset]` in high lane.
#[inline(always)]
unsafe fn load_init_9_to_15(src: *const u8, offset: usize) -> __m128i {
    let low = (src as *const u64).read_unaligned() as i64;
    let high = (src.add(offset - 8) as *const u64).read_unaligned() as i64;
    _mm_set_epi64x(high, low)
}

#[inline(always)]
unsafe fn write_vec_tail(dst: *mut u8, v: __m128i, rem: usize) {
    debug_assert!(rem > 0 && rem < 16);
    if rem >= 8 {
        let lo = _mm_cvtsi128_si64(v) as u64;
        (dst as *mut u64).write_unaligned(lo);
        let tail = _mm_srli_si128::<8>(v);
        let r = rem - 8;
        if r >= 4 {
            let hi = _mm_cvtsi128_si64(tail) as u64;
            (dst.add(8) as *mut u32).write_unaligned(hi as u32);
            (dst.add(rem - 4) as *mut u32).write_unaligned((hi >> ((r - 4) * 8)) as u32);
        } else if r > 0 {
            let hi = _mm_cvtsi128_si32(tail) as u32;
            if r >= 2 {
                (dst.add(8) as *mut u16).write_unaligned(hi as u16);
                if r == 3 {
                    *dst.add(10) = (hi >> 16) as u8;
                }
            } else {
                *dst.add(8) = hi as u8;
            }
        }
    } else {
        let lo = _mm_cvtsi128_si64(v) as u64;
        if rem >= 4 {
            (dst as *mut u32).write_unaligned(lo as u32);
            (dst.add(rem - 4) as *mut u32).write_unaligned((lo >> ((rem - 4) * 8)) as u32);
        } else if rem >= 2 {
            (dst as *mut u16).write_unaligned(lo as u16);
            if rem == 3 {
                *dst.add(2) = (lo >> 16) as u8;
            }
        } else {
            *dst = lo as u8;
        }
    }
}

macro_rules! decompress_offset_rotated_lt8 {
    (
        fn_name: $fn_name:ident,
        offset: $offset:expr,
        min_len: $min_len:expr,
        stride: $stride:expr,
        mask: $mask:expr,
        rotated_vecs: [$(($v_name:ident, $v_mask:expr)),+],
        unrolled_stores: |$out_u:ident, $copied_u:ident, $v_pat_u:ident| $unrolled_stores:block,
        intermediate: |$out_i:ident, $copied_i:ident, $v_pat_i:ident, $len_i:ident| $intermediate:block
    ) => {
        #[target_feature(enable = "bmi2,ssse3,sse4.1")]
        pub(super) unsafe fn $fn_name($out_u: *mut u8, src: *const u8, length: usize) {
            let v_raw = load_init_lt8(src, $offset);
            let $v_pat_u = _mm_shuffle_epi8(v_raw, $mask);
            let mut $copied_u = 0;

            if length >= $min_len {
                $(let $v_name = _mm_shuffle_epi8(v_raw, $v_mask);)*
                while $copied_u + $stride <= length {
                    $unrolled_stores
                    $copied_u += $stride;
                }
            }

            {
                let $out_i = $out_u;
                let $v_pat_i = $v_pat_u;
                let $len_i = length;
                let mut copied = $copied_u;
                {
                    let $copied_i = &mut copied;
                    let _ = ($out_i, $v_pat_i, &*$copied_i, $len_i);
                    $intermediate
                }
                $copied_u = copied;
            }

            while $copied_u + 16 <= length {
                _mm_storeu_si128($out_u.add($copied_u) as *mut __m128i, $v_pat_u);
                $copied_u += $offset;
            }

            if $copied_u < length {
                write_vec_tail($out_u.add($copied_u), $v_pat_u, length - $copied_u);
            }
        }
    }
}

macro_rules! decompress_offset_simple_9_to_15 {
    (
        fn_name: $fn_name:ident,
        offset: $offset:expr,
        mask: $mask:expr,
        unrolled: [$(($min:expr, $step:expr, [$($off:expr),+])),+]
    ) => {
        #[target_feature(enable = "bmi2,ssse3,sse4.1")]
        pub(super) unsafe fn $fn_name(out_next: *mut u8, src: *const u8, length: usize) {
            let v_raw = load_init_9_to_15(src, $offset);
            let v_pat = _mm_shuffle_epi8(v_raw, $mask);
            let mut copied = 0;

            $(
                while copied + $min <= length {
                    $(_mm_storeu_si128(out_next.add(copied + $off) as *mut __m128i, v_pat);)+
                    copied += $step;
                }
            )+

            while copied + 16 <= length {
                _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v_pat);
                copied += $offset;
            }

            if copied < length {
                write_vec_tail(out_next.add(copied), v_pat, length - copied);
            }
        }
    }
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
pub(super) unsafe fn decompress_fill_pattern_16(
    out_next: *mut u8,
    v: __m128i,
    src: *const u8,
    length: usize,
) {
    let mut i = 0;
    while i + 64 <= length {
        _mm_storeu_si128(out_next.add(i) as *mut __m128i, v);
        _mm_storeu_si128(out_next.add(i + 16) as *mut __m128i, v);
        _mm_storeu_si128(out_next.add(i + 32) as *mut __m128i, v);
        _mm_storeu_si128(out_next.add(i + 48) as *mut __m128i, v);
        i += 64;
    }
    while i + 16 <= length {
        _mm_storeu_si128(out_next.add(i) as *mut __m128i, v);
        i += 16;
    }
    if i < length {
        std::ptr::copy_nonoverlapping(src.add(i), out_next.add(i), length - i);
    }
}

#[target_feature(enable = "bmi2,ssse3,sse4.1")]
pub(super) unsafe fn decompress_fill_pattern(
    out_next: *mut u8,
    v_pattern: __m128i,
    length: usize,
) {
    let mut i = 0;
    while i + 64 <= length {
        _mm_storeu_si128(out_next.add(i) as *mut __m128i, v_pattern);
        _mm_storeu_si128(out_next.add(i + 16) as *mut __m128i, v_pattern);
        _mm_storeu_si128(out_next.add(i + 32) as *mut __m128i, v_pattern);
        _mm_storeu_si128(out_next.add(i + 48) as *mut __m128i, v_pattern);
        i += 64;
    }
    while i + 32 <= length {
        _mm_storeu_si128(out_next.add(i) as *mut __m128i, v_pattern);
        _mm_storeu_si128(out_next.add(i + 16) as *mut __m128i, v_pattern);
        i += 32;
    }
    if i + 16 <= length {
        _mm_storeu_si128(out_next.add(i) as *mut __m128i, v_pattern);
        i += 16;
    }
    if i < length {
        write_vec_tail(out_next.add(i), v_pattern, length - i);
    }
}

decompress_offset_rotated_lt8! {
    fn_name: decompress_offset_3,
    offset: 3,
    min_len: 48,
    stride: 48,
    mask: _mm_setr_epi8(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0),
    rotated_vecs: [
        (v_pat1, _mm_setr_epi8(1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1)),
        (v_pat2, _mm_setr_epi8(2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2))
    ],
    unrolled_stores: |out_next, copied, v_pat| {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v_pat);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v_pat1);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v_pat2);
    },
    intermediate: |_out_next, _copied, _v_pat, _length| {}
}

decompress_offset_rotated_lt8! {
    fn_name: decompress_offset_5,
    offset: 5,
    min_len: 80,
    stride: 80,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0),
    rotated_vecs: [
        (v_pat1, _mm_setr_epi8(1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1)),
        (v_pat2, _mm_setr_epi8(2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2)),
        (v_pat3, _mm_setr_epi8(3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3)),
        (v_pat4, _mm_setr_epi8(4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4))
    ],
    unrolled_stores: |out_next, copied, v_pat| {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v_pat);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v_pat1);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v_pat2);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v_pat3);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v_pat4);
    },
    intermediate: |out_next, copied, v_pat, length| {
        while *copied + 64 <= length {
            _mm_storeu_si128(out_next.add(*copied) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 5) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 10) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 15) as *mut __m128i, v_pat);
            *copied += 20;
        }
    }
}

decompress_offset_rotated_lt8! {
    fn_name: decompress_offset_6,
    offset: 6,
    min_len: 48,
    stride: 48,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3),
    rotated_vecs: [
        (v_pat1, _mm_setr_epi8(4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1)),
        (v_pat2, _mm_setr_epi8(2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5))
    ],
    unrolled_stores: |out_next, copied, v_pat| {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v_pat);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v_pat1);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v_pat2);
    },
    intermediate: |out_next, copied, v_pat, length| {
        while *copied + 64 <= length {
            _mm_storeu_si128(out_next.add(*copied) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 6) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 12) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 18) as *mut __m128i, v_pat);
            *copied += 24;
        }
    }
}

decompress_offset_rotated_lt8! {
    fn_name: decompress_offset_7,
    offset: 7,
    min_len: 112,
    stride: 112,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1),
    rotated_vecs: [
        (v_pat1, _mm_setr_epi8(2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3)),
        (v_pat2, _mm_setr_epi8(4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5)),
        (v_pat3, _mm_setr_epi8(6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0)),
        (v_pat4, _mm_setr_epi8(1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2)),
        (v_pat5, _mm_setr_epi8(3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4)),
        (v_pat6, _mm_setr_epi8(5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6))
    ],
    unrolled_stores: |out_next, copied, v_pat| {
        _mm_storeu_si128(out_next.add(copied) as *mut __m128i, v_pat);
        _mm_storeu_si128(out_next.add(copied + 16) as *mut __m128i, v_pat1);
        _mm_storeu_si128(out_next.add(copied + 32) as *mut __m128i, v_pat2);
        _mm_storeu_si128(out_next.add(copied + 48) as *mut __m128i, v_pat3);
        _mm_storeu_si128(out_next.add(copied + 64) as *mut __m128i, v_pat4);
        _mm_storeu_si128(out_next.add(copied + 80) as *mut __m128i, v_pat5);
        _mm_storeu_si128(out_next.add(copied + 96) as *mut __m128i, v_pat6);
    },
    intermediate: |out_next, copied, v_pat, length| {
        while *copied + 64 <= length {
            _mm_storeu_si128(out_next.add(*copied) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 7) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 14) as *mut __m128i, v_pat);
            _mm_storeu_si128(out_next.add(*copied + 21) as *mut __m128i, v_pat);
            *copied += 28;
        }
    }
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_9,
    offset: 9,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 15, 0, 1, 2, 3, 4, 5, 6),
    unrolled: [
        (80, 72, [0, 9, 18, 27, 36, 45, 54, 63]),
        (48, 36, [0, 9, 18, 27])
    ]
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_10,
    offset: 10,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 0, 1, 2, 3, 4, 5),
    unrolled: [
        (104, 80, [0, 10, 20, 30, 40, 50, 60, 70]),
        (64, 40, [0, 10, 20, 30])
    ]
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_11,
    offset: 11,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 0, 1, 2, 3, 4),
    unrolled: [
        (64, 44, [0, 11, 22, 33])
    ]
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_12,
    offset: 12,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3),
    unrolled: [
        (64, 48, [0, 12, 24, 36])
    ]
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_13,
    offset: 13,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 0, 1, 2),
    unrolled: [
        (120, 104, [0, 13, 26, 39, 52, 65, 78, 91]),
        (64, 52, [0, 13, 26, 39])
    ]
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_14,
    offset: 14,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 0, 1),
    unrolled: [
        (64, 56, [0, 14, 28, 42])
    ]
}

decompress_offset_simple_9_to_15! {
    fn_name: decompress_offset_15,
    offset: 15,
    mask: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 0),
    unrolled: [
        (64, 60, [0, 15, 30, 45])
    ]
}
