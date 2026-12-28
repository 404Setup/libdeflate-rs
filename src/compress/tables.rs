use crate::common::*;
use std::sync::OnceLock;

pub(super) const LENGTH_WRITE_TABLE: [u32; 260] = [
    3, 3, 3, 3, 16777220, 33554437, 50331654, 67108871, 83886088, 100663305, 117440522, 134283275,
    134283275, 151060493, 151060493, 167837711, 167837711, 184614929, 184614929, 201457683,
    201457683, 201457683, 201457683, 218234903, 218234903, 218234903, 218234903, 235012123,
    235012123, 235012123, 235012123, 251789343, 251789343, 251789343, 251789343, 268632099,
    268632099, 268632099, 268632099, 268632099, 268632099, 268632099, 268632099, 285409323,
    285409323, 285409323, 285409323, 285409323, 285409323, 285409323, 285409323, 302186547,
    302186547, 302186547, 302186547, 302186547, 302186547, 302186547, 302186547, 318963771,
    318963771, 318963771, 318963771, 318963771, 318963771, 318963771, 318963771, 335806531,
    335806531, 335806531, 335806531, 335806531, 335806531, 335806531, 335806531, 335806531,
    335806531, 335806531, 335806531, 335806531, 335806531, 335806531, 335806531, 352583763,
    352583763, 352583763, 352583763, 352583763, 352583763, 352583763, 352583763, 352583763,
    352583763, 352583763, 352583763, 352583763, 352583763, 352583763, 352583763, 369360995,
    369360995, 369360995, 369360995, 369360995, 369360995, 369360995, 369360995, 369360995,
    369360995, 369360995, 369360995, 369360995, 369360995, 369360995, 369360995, 386138227,
    386138227, 386138227, 386138227, 386138227, 386138227, 386138227, 386138227, 386138227,
    386138227, 386138227, 386138227, 386138227, 386138227, 386138227, 386138227, 402980995,
    402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995,
    402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995,
    402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995,
    402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 402980995, 419758243,
    419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243,
    419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243,
    419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243,
    419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 419758243, 436535491,
    436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491,
    436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491,
    436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491,
    436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 436535491, 453312739,
    453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 453312739,
    453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 453312739,
    453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 453312739,
    453312739, 453312739, 453312739, 453312739, 453312739, 453312739, 469762306, 3,
];

pub(super) const LENGTH_EXTRA_BITS_TABLE: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

pub(super) const OFFSET_BASE_TABLE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

pub(super) const OFFSET_EXTRA_BITS_TABLE: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

pub(super) const OFFSET_SLOT_TABLE_512: [u8; 512] = {
    let mut table = [0; 512];

    let mut offset: usize = 1;
    while offset <= 256 {
        let slot = if offset <= 2 {
            offset - 1
        } else {
            let off = (offset - 1) as u32;
            let l = 31 - off.leading_zeros();
            ((2 * l) + ((off >> (l - 1)) & 1)) as usize
        };
        table[offset] = slot as u8;
        offset += 1;
    }

    let mut k: u32 = 0;
    while k < 256 {
        if k >= 2 {
            let off = k << 7;
            let l = 31 - off.leading_zeros();
            let slot = ((2 * l) + ((off >> (l - 1)) & 1)) as usize;
            table[(256 + k) as usize] = slot as u8;
        }
        k += 1;
    }

    table
};

pub(super) const SLOT_TO_OBS_IDX: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0,
];

pub(super) const PRECODE_PERMUTATION: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

pub const MAX_LITLEN_CODEWORD_LEN: usize = 14;
pub const MAX_OFFSET_CODEWORD_LEN: usize = 15;
pub const MAX_PRE_CODEWORD_LEN: usize = 7;

// flush_bits_branchless requires bitcount (<8) + len (<=56) <= 63 for 4 literals or 1 match.
const _: () = assert!(4 * MAX_LITLEN_CODEWORD_LEN <= 56);
const _: () = assert!(MAX_LITLEN_CODEWORD_LEN + 5 + MAX_OFFSET_CODEWORD_LEN + 13 <= 56);

fn gen_codewords_from_lens(lens: &[u8], codewords: &mut [u32], max_len: usize) {
    let mut len_counts = [0u32; 16];
    for &l in lens {
        if l > 0 {
            len_counts[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for len in 1..=max_len {
        code = (code + len_counts[len - 1]) << 1;
        next_code[len] = code;
    }
    for (&len, cw) in lens.iter().zip(codewords.iter_mut()) {
        if len > 0 {
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            *cw = (c as u16).reverse_bits() as u32 >> (16 - len);
        }
    }
}

pub(super) struct StaticTables {
    pub(super) litlen_lens: [u8; DEFLATE_NUM_LITLEN_SYMS],
    pub(super) offset_lens: [u8; DEFLATE_NUM_OFFSET_SYMS],
    pub(super) litlen_table: [u64; DEFLATE_NUM_LITLEN_SYMS],
    pub(super) offset_table: [u64; DEFLATE_NUM_OFFSET_SYMS],
    pub(super) match_len_table: [u64; DEFLATE_MAX_MATCH_LEN + 1],
}

fn compute_static_tables() -> StaticTables {
    let mut litlen_lens = [0u8; DEFLATE_NUM_LITLEN_SYMS];
    let mut offset_lens = [5u8; DEFLATE_NUM_OFFSET_SYMS];
    let mut litlen_codewords = [0u32; DEFLATE_NUM_LITLEN_SYMS];
    let mut offset_codewords = [0u32; DEFLATE_NUM_OFFSET_SYMS];
    let mut litlen_table = [0u64; DEFLATE_NUM_LITLEN_SYMS];
    let mut offset_table = [0u64; DEFLATE_NUM_OFFSET_SYMS];
    let mut match_len_table = [0u64; DEFLATE_MAX_MATCH_LEN + 1];

    litlen_lens[0..144].fill(8);
    litlen_lens[144..256].fill(9);
    litlen_lens[256..280].fill(7);
    litlen_lens[280..288].fill(8);
    offset_lens.fill(5);

    gen_codewords_from_lens(&litlen_lens, &mut litlen_codewords, 9);
    gen_codewords_from_lens(&offset_lens, &mut offset_codewords, 5);

    for i in 0..DEFLATE_NUM_LITLEN_SYMS {
        litlen_table[i] = (litlen_codewords[i] as u64) | ((litlen_lens[i] as u64) << 32);
    }
    for i in 0..DEFLATE_NUM_OFFSET_SYMS {
        let mut entry = (offset_codewords[i] as u64) | ((offset_lens[i] as u64) << 32);
        if i < 30 {
            entry |= (OFFSET_EXTRA_BITS_TABLE[i] as u64) << 40;
            entry |= (OFFSET_BASE_TABLE[i] as u64) << 48;
        }
        offset_table[i] = entry;
    }

    for (len, dst) in match_len_table
        .iter_mut()
        .enumerate()
        .skip(3)
        .take(DEFLATE_MAX_MATCH_LEN - 2)
    {
        let len_info = LENGTH_WRITE_TABLE[len];
        let slot = (len_info >> 24) as usize;
        let extra = (len_info >> 16) as u8;
        let base = len_info as u16;

        let huff_entry = litlen_table[257 + slot];
        let code = huff_entry as u16;
        let huff_len = (huff_entry >> 32) as u8;

        let diff = (len as u32).wrapping_sub(base as u32);
        let total_len = huff_len as u32 + extra as u32;
        let val = (code as u32) | (diff << huff_len);

        *dst = (val as u64) | ((total_len as u64) << 32);
    }

    StaticTables {
        litlen_lens,
        offset_lens,
        litlen_table,
        offset_table,
        match_len_table,
    }
}

pub(super) fn static_tables() -> &'static StaticTables {
    static STATIC_TABLES: OnceLock<StaticTables> = OnceLock::new();
    STATIC_TABLES.get_or_init(compute_static_tables)
}

#[inline(always)]
pub(super) fn get_length_slot(len: usize) -> usize {
    debug_assert!(len < LENGTH_WRITE_TABLE.len());
    unsafe { (*LENGTH_WRITE_TABLE.get_unchecked(len) >> 24) as usize }
}

#[inline(always)]
pub(super) fn get_offset_slot(offset: usize) -> usize {
    debug_assert!((1..=DEFLATE_MAX_MATCH_OFFSET).contains(&offset));
    if offset <= 256 {
        unsafe { *OFFSET_SLOT_TABLE_512.get_unchecked(offset) as usize }
    } else {
        unsafe { *OFFSET_SLOT_TABLE_512.get_unchecked(256 + ((offset - 1) >> 7)) as usize }
    }
}

/// Exact cost in bits for encoding `processed` bytes as stored DEFLATE block(s)
/// starting at bit offset `bit_offset` within the output stream.
#[inline(always)]
pub(super) fn uncompressed_block_cost_at(processed: usize, bit_offset: usize) -> usize {
    let first_pad = (8 - ((bit_offset + 3) & 7)) & 7;
    let num_blocks = processed.div_ceil(65535).max(1);
    (processed * 8) + (num_blocks - 1) * 40 + 35 + first_pad
}
