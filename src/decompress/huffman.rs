use super::tables::*;
use super::{DecompressResult, Decompressor, refill_bits};
use crate::common::*;
use std::cmp::min;
use std::sync::OnceLock;

const STATIC_LITLEN_ENTRIES: usize = 1 << 9;

struct StaticHuffmanData {
    offset_decode_table: [u32; 1 << OFFSET_TABLEBITS],
    litlen_decode_table: [u32; STATIC_LITLEN_ENTRIES],
    litlen_tablebits: usize,
}

static STATIC_HUFFMAN_DATA: OnceLock<StaticHuffmanData> = OnceLock::new();

struct DecodeTableConfig<'a> {
    decode_results: &'a [u32],
    table_bits: usize,
    max_codeword_len: usize,
    allow_empty: bool,
    allow_single_sym: bool,
}

impl Decompressor {
    pub(super) fn build_precode_decode_table(&mut self) -> bool {
        let cfg = DecodeTableConfig {
            decode_results: &PRECODE_DECODE_RESULTS,
            table_bits: PRECODE_TABLEBITS,
            max_codeword_len: DEFLATE_MAX_PRE_CODEWORD_LEN,
            allow_empty: false,
            allow_single_sym: false,
        };
        build_decode_table(
            &mut self.precode_decode_table,
            &self.precode_lens[..DEFLATE_NUM_PRECODE_SYMS],
            &mut self.sorted_syms,
            None,
            &cfg,
        )
    }

    pub(super) fn build_litlen_decode_table(&mut self, num_litlen_syms: usize) -> bool {
        let cfg = DecodeTableConfig {
            decode_results: &LITLEN_DECODE_RESULTS,
            table_bits: LITLEN_TABLEBITS,
            max_codeword_len: DEFLATE_MAX_LITLEN_CODEWORD_LEN,
            allow_empty: false,
            allow_single_sym: true,
        };
        build_decode_table(
            &mut self.litlen_decode_table,
            &self.lens[..num_litlen_syms],
            &mut self.sorted_syms,
            Some(&mut self.litlen_tablebits),
            &cfg,
        )
    }

    pub(super) fn build_offset_decode_table(
        &mut self,
        num_litlen_syms: usize,
        num_offset_syms: usize,
    ) -> bool {
        let cfg = DecodeTableConfig {
            decode_results: &OFFSET_DECODE_RESULTS,
            table_bits: OFFSET_TABLEBITS,
            max_codeword_len: DEFLATE_MAX_OFFSET_CODEWORD_LEN,
            allow_empty: true,
            allow_single_sym: true,
        };
        build_decode_table(
            &mut self.offset_decode_table,
            &self.lens[num_litlen_syms..num_litlen_syms + num_offset_syms],
            &mut self.sorted_syms,
            None,
            &cfg,
        )
    }

    pub(crate) fn load_static_huffman_codes(&mut self) {
        if self.static_codes_loaded {
            return;
        }

        let data = STATIC_HUFFMAN_DATA.get_or_init(|| {
            let mut d = Decompressor::new();
            d.lens[..144].fill(8);
            d.lens[144..256].fill(9);
            d.lens[256..280].fill(7);
            d.lens[280..288].fill(8);
            d.lens[288..288 + 32].fill(5);
            d.build_offset_decode_table(288, 32);
            d.build_litlen_decode_table(288);
            debug_assert_eq!(1 << d.litlen_tablebits, STATIC_LITLEN_ENTRIES);

            let mut offset_decode_table = [0u32; 1 << OFFSET_TABLEBITS];
            let mut litlen_decode_table = [0u32; STATIC_LITLEN_ENTRIES];
            offset_decode_table.copy_from_slice(&d.offset_decode_table[..1 << OFFSET_TABLEBITS]);
            litlen_decode_table.copy_from_slice(&d.litlen_decode_table[..STATIC_LITLEN_ENTRIES]);

            StaticHuffmanData {
                offset_decode_table,
                litlen_decode_table,
                litlen_tablebits: d.litlen_tablebits,
            }
        });

        // Static Huffman codes have max litlen len 9 (512 entries, no subtables)
        // and max offset len 5 (256 entries within OFFSET_TABLEBITS=8, no subtables).
        self.offset_decode_table[..1 << OFFSET_TABLEBITS]
            .copy_from_slice(&data.offset_decode_table);
        self.litlen_decode_table[..STATIC_LITLEN_ENTRIES]
            .copy_from_slice(&data.litlen_decode_table);
        self.litlen_tablebits = data.litlen_tablebits;
        self.static_codes_loaded = true;
    }

    fn read_precode_lens(
        &mut self,
        input: &[u8],
        in_idx: &mut usize,
        num_precode_syms: usize,
    ) -> DecompressResult {
        const PERMUTATION: [usize; 19] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];
        for &sym in &PERMUTATION[..num_precode_syms] {
            refill_bits!(input, *in_idx, self.bitbuf, self.bitsleft);
            if self.bitsleft < 3 {
                return DecompressResult::ShortInput;
            }
            self.precode_lens[sym] = (self.bitbuf & 7) as u8;
            self.bitbuf >>= 3;
            self.bitsleft -= 3;
        }
        for &sym in &PERMUTATION[num_precode_syms..] {
            self.precode_lens[sym] = 0;
        }
        if !self.build_precode_decode_table() {
            return DecompressResult::BadData;
        }
        DecompressResult::Success
    }

    fn read_huffman_lens(
        &mut self,
        input: &[u8],
        in_idx: &mut usize,
        total_syms: usize,
    ) -> DecompressResult {
        let mut i = 0;
        while i < total_syms {
            refill_bits!(input, *in_idx, self.bitbuf, self.bitsleft);
            let entry =
                self.precode_decode_table[(self.bitbuf & ((1 << PRECODE_TABLEBITS) - 1)) as usize];
            let total_bits = entry & 0xFF;
            if self.bitsleft < total_bits {
                return DecompressResult::ShortInput;
            }
            self.bitbuf >>= total_bits;
            self.bitsleft -= total_bits;
            let presym = entry >> 16;
            if presym < 16 {
                self.lens[i] = presym as u8;
                i += 1;
                continue;
            }
            let (rep_val, base_count, extra_bits) = match presym {
                16 if i > 0 => (self.lens[i - 1], 3, 2),
                17 => (0, 3, 3),
                18 => (0, 11, 7),
                _ => return DecompressResult::BadData,
            };
            if self.bitsleft < extra_bits {
                return DecompressResult::ShortInput;
            }
            let rep_count = base_count + (self.bitbuf & ((1 << extra_bits) - 1)) as usize;
            if rep_count > total_syms - i {
                return DecompressResult::BadData;
            }
            self.bitbuf >>= extra_bits;
            self.bitsleft -= extra_bits;
            self.lens[i..i + rep_count].fill(rep_val);
            i += rep_count;
        }
        DecompressResult::Success
    }

    pub(crate) fn read_dynamic_huffman_header(
        &mut self,
        input: &[u8],
        in_idx: &mut usize,
    ) -> DecompressResult {
        refill_bits!(input, *in_idx, self.bitbuf, self.bitsleft);
        if self.bitsleft < 14 {
            return DecompressResult::ShortInput;
        }
        let num_litlen_syms = 257 + ((self.bitbuf & 0x1F) as usize);
        let num_offset_syms = 1 + (((self.bitbuf >> 5) & 0x1F) as usize);
        let num_precode_syms = 4 + (((self.bitbuf >> 10) & 0xF) as usize);
        self.bitbuf >>= 14;
        self.bitsleft -= 14;

        let res_precode = self.read_precode_lens(input, in_idx, num_precode_syms);
        if res_precode != DecompressResult::Success {
            return res_precode;
        }

        let total_syms = num_litlen_syms + num_offset_syms;
        let res_huffman = self.read_huffman_lens(input, in_idx, total_syms);
        if res_huffman != DecompressResult::Success {
            return res_huffman;
        }
        if self.lens[DEFLATE_END_OF_BLOCK] == 0 {
            return DecompressResult::BadData;
        }

        // Either builder can overwrite cached tables before reporting failure.
        self.static_codes_loaded = false;
        if !self.build_offset_decode_table(num_litlen_syms, num_offset_syms) {
            return DecompressResult::BadData;
        }
        if !self.build_litlen_decode_table(num_litlen_syms) {
            return DecompressResult::BadData;
        }
        DecompressResult::Success
    }
}

#[inline(always)]
fn make_decode_table_entry(decode_results: &[u32], sym: usize, len: u32) -> u32 {
    decode_results[sym] + (len << 8) + len
}

fn build_decode_table(
    decode_table: &mut [u32],
    lens: &[u8],
    sorted_syms: &mut [u16],
    table_bits_ret: Option<&mut usize>,
    cfg: &DecodeTableConfig<'_>,
) -> bool {
    let mut table_bits = cfg.table_bits;
    let mut len_counts = [0u32; DEFLATE_MAX_CODEWORD_LEN + 1];
    let mut offsets = [0u32; DEFLATE_MAX_CODEWORD_LEN + 1];
    for &len in lens {
        if len as usize > cfg.max_codeword_len {
            return false;
        }
        len_counts[len as usize] += 1;
    }
    let mut actual_max_len = cfg.max_codeword_len;
    while actual_max_len > 1 && len_counts[actual_max_len] == 0 {
        actual_max_len -= 1;
    }
    if let Some(tb_ret) = table_bits_ret {
        table_bits = min(table_bits, actual_max_len);
        *tb_ret = table_bits;
    }
    offsets[0] = 0;
    offsets[1] = len_counts[0];
    let mut codespace_used = 0u32;
    for len in 1..actual_max_len {
        offsets[len + 1] = offsets[len] + len_counts[len];
        codespace_used = (codespace_used << 1) + len_counts[len];
    }
    codespace_used = (codespace_used << 1) + len_counts[actual_max_len];
    for (sym, &len) in lens.iter().enumerate() {
        sorted_syms[offsets[len as usize] as usize] = sym as u16;
        offsets[len as usize] += 1;
    }
    if codespace_used > (1 << actual_max_len) {
        return false;
    }
    if codespace_used < (1 << actual_max_len) {
        if codespace_used == 0 {
            if !cfg.allow_empty {
                return false;
            }
            decode_table[..(1 << table_bits)].fill(HUFFDEC_EXCEPTIONAL);
            return true;
        }
        if !cfg.allow_single_sym
            || codespace_used != (1 << (actual_max_len - 1))
            || len_counts[1] != 1
        {
            return false;
        }
        let sym = sorted_syms[offsets[0] as usize] as usize;
        let entry = make_decode_table_entry(cfg.decode_results, sym, 1);
        let invalid = HUFFDEC_EXCEPTIONAL | (1 << 8) | 1;
        for (i, slot) in decode_table[..(1 << table_bits)].iter_mut().enumerate() {
            *slot = if (i & 1) == 0 { entry } else { invalid };
        }
        return true;
    }
    let mut sym_ptr = offsets[0] as usize;
    let mut codeword = 0u32;
    let mut len = 1;
    while len <= DEFLATE_MAX_CODEWORD_LEN && len_counts[len] == 0 {
        len += 1;
    }
    if len > DEFLATE_MAX_CODEWORD_LEN {
        return true;
    }
    let mut cur_table_end: usize = 1 << len;
    while len <= table_bits {
        let mut count = len_counts[len];
        while count > 0 {
            decode_table[codeword as usize] = make_decode_table_entry(
                cfg.decode_results,
                sorted_syms[sym_ptr] as usize,
                len as u32,
            );
            sym_ptr += 1;
            if codeword == (cur_table_end as u32) - 1 {
                for _ in len..table_bits {
                    let size = cur_table_end;
                    decode_table.copy_within(0..size, size);
                    cur_table_end <<= 1;
                }
                return true;
            }
            let diff = codeword ^ ((cur_table_end as u32) - 1);
            let bit = 1 << bsr32(diff);
            codeword &= bit - 1;
            codeword |= bit;
            count -= 1;
        }
        loop {
            len += 1;
            if len <= table_bits {
                let size = cur_table_end;
                decode_table.copy_within(0..size, size);
                cur_table_end <<= 1;
            }
            if len > DEFLATE_MAX_CODEWORD_LEN {
                return true;
            }
            if len_counts[len] != 0 {
                break;
            }
        }
    }
    cur_table_end = 1 << table_bits;
    let mut subtable_prefix = !0u32;
    let mut subtable_start: usize = 0;
    loop {
        if (codeword & ((1 << table_bits) - 1)) != subtable_prefix {
            subtable_prefix = codeword & ((1 << table_bits) - 1);
            subtable_start = cur_table_end;
            let mut subtable_bits = len - table_bits;
            let mut sub_codespace_used = len_counts[len];
            while sub_codespace_used < (1 << subtable_bits) {
                subtable_bits += 1;
                sub_codespace_used = (sub_codespace_used << 1)
                    + if table_bits + subtable_bits <= DEFLATE_MAX_CODEWORD_LEN {
                        len_counts[table_bits + subtable_bits]
                    } else {
                        0
                    };
            }
            cur_table_end = subtable_start + (1 << subtable_bits);
            decode_table[subtable_prefix as usize] = ((subtable_start as u32) << 16)
                | HUFFDEC_EXCEPTIONAL
                | HUFFDEC_SUBTABLE_POINTER
                | ((subtable_bits as u32) << 8)
                | (table_bits as u32);
        }
        let entry = make_decode_table_entry(
            cfg.decode_results,
            sorted_syms[sym_ptr] as usize,
            (len - table_bits) as u32,
        );
        sym_ptr += 1;
        let mut i = subtable_start + (codeword >> table_bits) as usize;
        let stride = 1 << (len - table_bits);
        while i < cur_table_end {
            decode_table[i] = entry;
            i += stride;
        }
        if codeword == (1 << len) - 1 {
            return true;
        }
        let bit = 1 << bsr32(codeword ^ ((1 << len) - 1));
        codeword &= bit - 1;
        codeword |= bit;
        len_counts[len] -= 1;
        while len_counts[len] == 0 {
            len += 1;
            if len > DEFLATE_MAX_CODEWORD_LEN {
                return true;
            }
        }
    }
}
