use libdeflate::decompress::{DecompressResult, Decompressor};

// Encode a dynamic header with a complete precode supporting all 19 symbols.
fn dynamic_header(lengths: &[u8], repeat: Option<u8>) -> Vec<u8> {
    let mut bits = Vec::new();
    let mut write = |value: u32, count: u32| {
        bits.extend((0..count).map(|i| ((value >> i) & 1) as u8));
    };
    write(5, 3); // Final dynamic block.
    write(0, 5); // 257 literal/length symbols.
    write(0, 5); // One distance symbol.
    write(15, 4); // All 19 precode lengths.
    for sym in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ] {
        write(if sym < 13 { 4 } else { 5 }, 3);
    }
    for sym in lengths.iter().copied().chain(repeat) {
        let (code, len) = if sym < 13 {
            (sym as u32, 4)
        } else {
            (sym as u32 + 13, 5)
        };
        write(code.reverse_bits() >> (32 - len), len);
    }
    if let Some(sym) = repeat {
        write(
            0,
            match sym {
                16 => 2,
                17 => 3,
                18 => 7,
                _ => unreachable!(),
            },
        );
    }
    write(0, 1); // End-of-block for the single-symbol literal/length tree.
    bits.chunks(8)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0, |byte, (i, bit)| byte | (bit << i))
        })
        .collect()
}

#[test]
fn rejects_code_length_repeats_past_header_end() {
    let mut lengths = vec![0; 257];
    lengths[256] = 1;
    for repeat in [16, 17, 18] {
        let input = dynamic_header(&lengths, Some(repeat));
        assert!(
            libdeflater::Decompressor::new()
                .deflate_decompress(&input, &mut [])
                .is_err()
        );
        assert_eq!(
            Decompressor::new().decompress(&input, &mut []).0,
            DecompressResult::BadData
        );
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&input, &mut [], &mut 0)
                .0,
            DecompressResult::BadData
        );
    }
    lengths.push(0);
    let valid = dynamic_header(&lengths, None);
    assert_eq!(
        Decompressor::new().decompress(&valid, &mut []).0,
        DecompressResult::Success
    );
    assert_eq!(
        libdeflater::Decompressor::new()
            .deflate_decompress(&valid, &mut [])
            .unwrap(),
        0
    );
}

#[test]
fn failed_dynamic_header_does_not_poison_static_tables() {
    let data = vec![b'a'; 1024];
    let fixed = libdeflate::Compressor::new(1)
        .unwrap()
        .compress_deflate(&data)
        .unwrap();
    assert_eq!((fixed[0] >> 1) & 3, 1);
    let mut decoder = Decompressor::new();
    let mut output = vec![0; data.len()];
    assert_eq!(
        decoder.decompress(&fixed, &mut output).0,
        DecompressResult::Success
    );
    let mut lengths = vec![0; 258];
    for i in [0, 1, 2, 256, 257] {
        lengths[i] = 1;
    }
    let invalid = dynamic_header(&lengths, None);
    assert_eq!(
        decoder.decompress(&invalid, &mut output).0,
        DecompressResult::BadData
    );
    assert_eq!(
        decoder.decompress(&fixed, &mut output).0,
        DecompressResult::Success
    );
    assert_eq!(output, data);
}

#[test]
fn streaming_preserves_prefetched_stored_header_and_body() {
    // Fixed + stored, stored with prefetched payload, and consecutive stored blocks.
    for (input, expected) in [
        (&[0x4a, 0x04, 0x04, 1, 0, 0xfe, 0xff, b'b'][..], &b"ab"[..]),
        (&[1, 3, 0, 0xfc, 0xff, b'a', b'b', b'c'], &b"abc"[..]),
        (
            &[
                0x4a, 0x04, 0, 1, 0, 0xfe, 0xff, b'b', 1, 1, 0, 0xfe, 0xff, b'c',
            ],
            &b"abc"[..],
        ),
    ] {
        let mut output = vec![0; expected.len()];
        assert_eq!(
            libdeflater::Decompressor::new()
                .deflate_decompress(input, &mut output)
                .unwrap(),
            expected.len()
        );
        assert_eq!(output, expected);
        for split in 0..=input.len() {
            for first_size in 0..=expected.len() {
                output.fill(0);
                let mut decoder = Decompressor::new();
                let mut written = 0;
                let (result, consumed, _) = decoder.decompress_streaming(
                    &input[..split],
                    &mut output[..first_size],
                    &mut written,
                );
                assert_ne!(result, DecompressResult::BadData);
                let (result, _, _) =
                    decoder.decompress_streaming(&input[consumed..], &mut output, &mut written);
                assert_eq!(
                    result,
                    DecompressResult::Success,
                    "split={split}, first_size={first_size}"
                );
                assert_eq!(written, expected.len());
                assert_eq!(output, expected);
            }
        }
    }
}

#[test]
fn streaming_rejects_output_position_past_buffer() {
    let mut decoder = Decompressor::new();
    let mut position = 1;
    assert_eq!(
        decoder.decompress_streaming(&[1, 0, 0, 255, 255], &mut [], &mut position),
        (DecompressResult::InsufficientSpace, 0, 0)
    );
    assert_eq!(position, 1);
}

#[test]
fn one_shot_reports_stream_end_before_trailing_bytes() {
    let data: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    for level in [0, 1, 6] {
        let mut compressor = libdeflate::Compressor::new(level).unwrap();
        for format in 0..3 {
            let mut input = match format {
                0 => compressor.compress_deflate(&data),
                1 => compressor.compress_zlib(&data),
                _ => compressor.compress_gzip(&data),
            }
            .unwrap();
            let compressed_size = input.len();
            input.extend_from_slice(&[0xa5; 32]);
            let mut decoder = Decompressor::new();
            let mut output = vec![0; data.len()];
            let (result, consumed, produced) = match format {
                0 => decoder.decompress(&input, &mut output),
                1 => decoder.decompress_zlib(&input, &mut output),
                _ => decoder.decompress_gzip(&input, &mut output),
            };
            assert_eq!(
                result,
                DecompressResult::Success,
                "level={level}, format={format}"
            );
            assert_eq!(consumed, compressed_size, "level={level}, format={format}");
            assert_eq!(produced, data.len());
            assert_eq!(output, data);
        }
    }
}

struct BitWriter {
    bits: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }
    fn write(&mut self, value: u32, count: u32) {
        for i in 0..count {
            let bit = if i < 32 { (value >> i) & 1 } else { 0 };
            self.bits.push(bit as u8);
        }
    }
    fn write_huff(&mut self, code: u32, len: u32) {
        for i in (0..len).rev() {
            self.bits.push(((code >> i) & 1) as u8);
        }
    }
    fn finish(self) -> Vec<u8> {
        self.bits
            .chunks(8)
            .map(|c| c.iter().enumerate().fold(0, |b, (i, &bit)| b | (bit << i)))
            .collect()
    }
}

fn build_dynamic_stream(
    litlen_lens: &[u8],
    offset_lens: &[u8],
    body_fn: impl FnOnce(&mut BitWriter),
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write(5, 3);
    bw.write((litlen_lens.len() - 257) as u32, 5);
    bw.write((offset_lens.len() - 1) as u32, 5);
    bw.write(15, 4);
    for sym in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ] {
        bw.write(if sym < 13 { 4 } else { 5 }, 3);
    }
    for &sym in litlen_lens.iter().chain(offset_lens.iter()) {
        let (code, len) = if sym < 13 {
            (sym as u32, 4)
        } else {
            (sym as u32 + 13, 5)
        };
        bw.write_huff(code, len);
    }
    body_fn(&mut bw);
    bw.finish()
}

fn static_match_stream(offset: usize, length: usize, prefix_len: usize, pad_bytes: usize) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write(3, 3);
    for i in 0..prefix_len {
        let byte = (i % 97) as u8;
        bw.write_huff(0b00110000 + byte as u32, 8);
    }
    let len_bases = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    let len_extras = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let lslot = (0..len_bases.len())
        .find(|&s| s + 1 == len_bases.len() || length < len_bases[s + 1])
        .unwrap();
    let lsym = 257 + lslot;
    if lsym <= 279 {
        bw.write_huff((lsym - 256) as u32, 7);
    } else {
        bw.write_huff(0b11000000 + (lsym - 280) as u32, 8);
    }
    if len_extras[lslot] > 0 {
        bw.write((length - len_bases[lslot]) as u32, len_extras[lslot] as u32);
    }

    let off_bases = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    let off_extras = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    let oslot = (0..off_bases.len())
        .find(|&s| s + 1 == off_bases.len() || offset < off_bases[s + 1])
        .unwrap();
    bw.write_huff(oslot as u32, 5);
    if off_extras[oslot] > 0 {
        bw.write((offset - off_bases[oslot]) as u32, off_extras[oslot] as u32);
    }

    bw.write_huff(0, 7);
    let mut out = bw.finish();
    out.resize(out.len() + pad_bytes, 0);
    out
}

#[test]
fn rejects_invalid_back_reference_in_fast_and_fallback_paths() {
    for pad_bytes in [0, 32] {
        let input = static_match_stream(10, 5, 2, pad_bytes);
        let mut out = vec![0u8; 1024];
        assert_eq!(
            Decompressor::new().decompress(&input, &mut out).0,
            DecompressResult::BadData,
            "one-shot pad={pad_bytes}"
        );
        let mut out_idx = 0;
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&input, &mut out, &mut out_idx)
                .0,
            DecompressResult::BadData,
            "streaming pad={pad_bytes}"
        );
    }
}

#[test]
fn rejects_invalid_dynamic_huffman_tables_and_empty_offset_use() {
    // All-zero precode table.
    let mut bw = BitWriter::new();
    bw.write(5, 3);
    bw.write(0, 5);
    bw.write(0, 5);
    bw.write(0, 4);
    bw.write(0, 12);
    bw.write(0, 516);
    let zero_precode = bw.finish();
    assert_eq!(
        Decompressor::new()
            .decompress(&zero_precode, &mut [0u8; 1024])
            .0,
        DecompressResult::BadData
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&zero_precode, &mut [0u8; 1024], &mut 0)
            .0,
        DecompressResult::BadData
    );

    // All-zero litlen table.
    let zero_litlen = build_dynamic_stream(&vec![0u8; 257], &[1u8], |bw| bw.write(0, 64));
    assert_eq!(
        Decompressor::new()
            .decompress(&zero_litlen, &mut [0u8; 1024])
            .0,
        DecompressResult::BadData
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&zero_litlen, &mut [0u8; 1024], &mut 0)
            .0,
        DecompressResult::BadData
    );

    // Non-empty litlen table without end-of-block symbol (256).
    let mut litlen_no_eob = vec![0u8; 257];
    litlen_no_eob[0] = 1;
    litlen_no_eob[1] = 1;
    let no_eob = build_dynamic_stream(&litlen_no_eob, &[0u8], |bw| bw.write(0, 64));
    assert_eq!(
        Decompressor::new().decompress(&no_eob, &mut [0u8; 1024]).0,
        DecompressResult::BadData
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&no_eob, &mut [0u8; 1024], &mut 0)
            .0,
        DecompressResult::BadData
    );

    // Valid literal-only dynamic block with an empty offset table.
    let mut litlen_only = vec![0u8; 257];
    litlen_only[b'A' as usize] = 1;
    litlen_only[256] = 1;
    let valid_no_off = build_dynamic_stream(&litlen_only, &[0u8], |bw| {
        bw.write_huff(0, 1);
        bw.write_huff(1, 1);
    });
    let mut out = [0u8; 16];
    assert_eq!(
        Decompressor::new().decompress(&valid_no_off, &mut out),
        (DecompressResult::Success, valid_no_off.len(), 1)
    );
    assert_eq!(out[0], b'A');

    // Empty offset table where a match actually invokes an offset symbol (fast and fallback paths).
    for pad_bits in [0u32, 256u32] {
        let mut litlen_match = vec![0u8; 258];
        litlen_match[b'A' as usize] = 1;
        litlen_match[256] = 2;
        litlen_match[257] = 2;
        let used_empty_off = build_dynamic_stream(&litlen_match, &[0u8], |bw| {
            bw.write_huff(0, 1);
            bw.write_huff(0b11, 2);
            bw.write(0, 1);
            bw.write_huff(0b10, 2);
            bw.write(0, pad_bits);
        });
        assert_eq!(
            Decompressor::new()
                .decompress(&used_empty_off, &mut [0u8; 512])
                .0,
            DecompressResult::BadData,
            "one-shot pad_bits={pad_bits}"
        );
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&used_empty_off, &mut [0u8; 512], &mut 0)
                .0,
            DecompressResult::BadData,
            "streaming pad_bits={pad_bits}"
        );
    }

    // Reserved offset symbol 30 used in bitstream with insufficient history.
    let mut litlen_match = vec![0u8; 258];
    litlen_match[b'A' as usize] = 1;
    litlen_match[256] = 2;
    litlen_match[257] = 2;
    let mut off_reserved = vec![0u8; 31];
    off_reserved[30] = 1;
    let used_reserved_off = build_dynamic_stream(&litlen_match, &off_reserved, |bw| {
        bw.write_huff(0, 1);
        bw.write_huff(0b11, 2);
        bw.write(0, 1);
        bw.write(0, 13);
        bw.write_huff(0b10, 2);
        bw.write(0, 256);
    });
    assert_eq!(
        Decompressor::new()
            .decompress(&used_reserved_off, &mut [0u8; 512])
            .0,
        DecompressResult::BadData
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&used_reserved_off, &mut [0u8; 512], &mut 0)
            .0,
        DecompressResult::BadData
    );
}

#[test]
fn gzip_rejects_truncated_optional_header_fields() {
    let mut d = Decompressor::new();
    // FEXTRA with xlen larger than buffer.
    let mut fextra = vec![0x1f, 0x8b, 8, 0x04, 0, 0, 0, 0, 0, 255];
    fextra.extend_from_slice(&100u16.to_le_bytes());
    fextra.extend_from_slice(&[0u8; 10]);
    assert_eq!(
        d.decompress_gzip(&fextra, &mut [0u8; 16]).0,
        DecompressResult::ShortInput
    );

    // FNAME without NUL terminator.
    let mut fname = vec![0x1f, 0x8b, 8, 0x08, 0, 0, 0, 0, 0, 255];
    fname.extend_from_slice(b"unterminated");
    assert_eq!(
        d.decompress_gzip(&fname, &mut [0u8; 16]).0,
        DecompressResult::ShortInput
    );

    // FCOMMENT without NUL terminator.
    let mut fcomment = vec![0x1f, 0x8b, 8, 0x10, 0, 0, 0, 0, 0, 255];
    fcomment.extend_from_slice(b"unterminated");
    assert_eq!(
        d.decompress_gzip(&fcomment, &mut [0u8; 16]).0,
        DecompressResult::ShortInput
    );
}

#[test]
fn exhaustive_match_offsets_1_to_65_all_lengths() {
    for offset in 1..=65 {
        for length in 3..=258 {
            let prefix_len = offset + 32;
            let mut expected: Vec<u8> = (0..prefix_len).map(|i| (i % 97) as u8).collect();
            for _ in 0..length {
                let b = expected[expected.len() - offset];
                expected.push(b);
            }
            let s_fast = static_match_stream(offset, length, prefix_len, 32);
            let mut out = vec![0u8; expected.len() + 300];
            let (res, _, n) = Decompressor::new().decompress(&s_fast, &mut out);
            assert_eq!(
                res,
                DecompressResult::Success,
                "fast offset={offset} len={length}"
            );
            assert_eq!(&out[..n], &expected[..], "fast offset={offset} len={length}");

            let mut idx = 0;
            let (res2, _, n2) =
                Decompressor::new().decompress_streaming(&s_fast, &mut out, &mut idx);
            assert_eq!(
                res2,
                DecompressResult::Success,
                "stream offset={offset} len={length}"
            );
            assert_eq!(
                &out[..n2],
                &expected[..],
                "stream offset={offset} len={length}"
            );
        }
    }
}

#[test]
fn fast_loop_eob_after_refill_reports_exact_consumed_and_handles_multiblock() {
    // Emit a non-final static block (varying literal count so bitsleft < 32 triggers
    // a refill right before EOB) followed by a final static block with trailing padding.
    for lit_count in 0..32usize {
        let mut bw = BitWriter::new();
        bw.write(2, 3); // BFINAL=0, BTYPE=01 (static)
        for i in 0..lit_count {
            let b = (i % 96) as u8;
            bw.write_huff(0b00110000 + b as u32, 8);
        }
        bw.write_huff(0, 7); // EOB of block 1
        let block1_bits = bw.bits.len();

        bw.write(3, 3); // BFINAL=1, BTYPE=01 (static)
        bw.write_huff(0b00110000 + b'Z' as u32, 8);
        bw.write_huff(0, 7); // EOB of block 2
        let exact_bytes = bw.bits.len().div_ceil(8);

        let mut stream = bw.finish();
        stream.resize(exact_bytes + 32, 0xA5);

        let mut expected: Vec<u8> = (0..lit_count).map(|i| (i % 96) as u8).collect();
        expected.push(b'Z');

        let mut out = vec![0u8; expected.len() + 512];
        let (res, consumed, produced) = Decompressor::new().decompress(&stream, &mut out);
        assert_eq!(
            res,
            DecompressResult::Success,
            "lit_count={lit_count} block1_bits={block1_bits}"
        );
        assert_eq!(consumed, exact_bytes, "lit_count={lit_count}");
        assert_eq!(produced, expected.len(), "lit_count={lit_count}");
        assert_eq!(&out[..produced], &expected[..], "lit_count={lit_count}");

        // Also verify single final block with varying literal counts + trailing bytes.
        let mut bw1 = BitWriter::new();
        bw1.write(3, 3);
        for i in 0..lit_count {
            let b = (i % 96) as u8;
            bw1.write_huff(0b00110000 + b as u32, 8);
        }
        bw1.write_huff(0, 7);
        let single_exact = bw1.bits.len().div_ceil(8);
        let mut single = bw1.finish();
        single.resize(single_exact + 32, 0x5A);
        let (res1, consumed1, produced1) = Decompressor::new().decompress(&single, &mut out);
        assert_eq!(res1, DecompressResult::Success, "single lit_count={lit_count}");
        assert_eq!(consumed1, single_exact, "single lit_count={lit_count}");
        assert_eq!(produced1, lit_count, "single lit_count={lit_count}");
        assert_eq!(
            &out[..produced1],
            &expected[..lit_count],
            "single lit_count={lit_count}"
        );
    }
}

#[test]
fn rejects_reserved_litlen_and_offset_symbols_even_with_full_history() {
    // Emit a stored block of 32768 bytes first so any decoded offset (<= 32768)
    // would be within history unless the symbol itself is rejected.
    let mut prefix = vec![0x00, 0x00, 0x80, 0xFF, 0x7F];
    prefix.resize(5 + 32768, b'A');

    // Reserved litlen symbols 286 and 287.
    for bad_litlen in [286usize, 287usize] {
        let mut litlen_lens = vec![0u8; bad_litlen + 1];
        litlen_lens[256] = 1;
        litlen_lens[bad_litlen] = 1;
        let block = build_dynamic_stream(&litlen_lens, &[0u8], |bw| {
            bw.write_huff(1, 1); // symbol 286 or 287
            bw.write_huff(0, 1); // EOB
            bw.write(0, 256);
        });
        let mut stream = prefix.clone();
        stream.extend_from_slice(&block);
        let mut out = vec![0u8; 32768 + 1024];
        assert_eq!(
            Decompressor::new().decompress(&stream, &mut out).0,
            DecompressResult::BadData,
            "one-shot bad_litlen={bad_litlen}"
        );
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&stream, &mut out, &mut 0)
                .0,
            DecompressResult::BadData,
            "streaming bad_litlen={bad_litlen}"
        );
    }

    // Reserved offset symbols 30 and 31.
    for bad_off in [30usize, 31usize] {
        let mut litlen_lens = vec![0u8; 258];
        litlen_lens[256] = 1;
        litlen_lens[257] = 1;
        let mut off_lens = vec![0u8; bad_off + 1];
        off_lens[bad_off] = 1;
        let block = build_dynamic_stream(&litlen_lens, &off_lens, |bw| {
            bw.write_huff(1, 1); // length 3 (sym 257)
            bw.write_huff(0, 1); // reserved offset sym 30 or 31
            bw.write(0, 13);
            bw.write_huff(0, 1); // EOB
            bw.write(0, 256);
        });
        let mut stream = prefix.clone();
        stream.extend_from_slice(&block);
        let mut out = vec![0u8; 32768 + 1024];
        assert_eq!(
            Decompressor::new().decompress(&stream, &mut out).0,
            DecompressResult::BadData,
            "one-shot bad_off={bad_off}"
        );
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&stream, &mut out, &mut 0)
                .0,
            DecompressResult::BadData,
            "streaming bad_off={bad_off}"
        );
    }
}

#[test]
fn streaming_short_input_on_truncated_reserved_symbol() {
    // 0..=7 have lengths 1..=8, reserved sym 286 has length 9 (canonical 0b111111110),
    // and sym 256 (EOB) + sym 257 have length 10. With only 8 '1' bits present, zero-padding
    // matches sym 286 even though only 8 bits remain (< 9), so streaming must ask for more input.
    let mut litlen_lens = vec![0u8; 287];
    for (sym, len) in litlen_lens.iter_mut().enumerate().take(8) {
        *len = (sym + 1) as u8;
    }
    litlen_lens[286] = 9;
    litlen_lens[256] = 10;
    litlen_lens[257] = 10;

    let mut bw = BitWriter::new();
    bw.write(5, 3);
    bw.write((litlen_lens.len() - 257) as u32, 5);
    bw.write(0, 5); // 1 offset symbol
    bw.write(15, 4);
    for sym in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ] {
        bw.write(if sym < 13 { 4 } else { 5 }, 3);
    }
    for &sym in litlen_lens.iter().chain([0u8].iter()) {
        let (code, len) = if sym < 13 {
            (sym as u32, 4)
        } else {
            (sym as u32 + 13, 5)
        };
        bw.write_huff(code, len);
    }
    // Align to a byte boundary using the 1-bit literal 0 (code 0), then push 8 '1' bits
    // so exactly 8 bits remain in the stream (fewer than sym 286's 9-bit length).
    let header_bits = bw.bits.len();
    let pad_to_byte = (8 - (header_bits % 8)) % 8;
    for _ in 0..pad_to_byte {
        bw.write_huff(0, 1);
    }
    for _ in 0..8 {
        bw.bits.push(1);
    }
    let truncated = bw.finish();
    let mut out = vec![0u8; 64];
    let mut out_idx = 0;
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&truncated, &mut out, &mut out_idx)
            .0,
        DecompressResult::ShortInput
    );

    // Adding the 9th bit (0) and trailing padding completes sym 286 -> must fail with BadData.
    let mut full_bw = BitWriter::new();
    full_bw.write(5, 3);
    full_bw.write((litlen_lens.len() - 257) as u32, 5);
    full_bw.write(0, 5);
    full_bw.write(15, 4);
    for sym in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ] {
        full_bw.write(if sym < 13 { 4 } else { 5 }, 3);
    }
    for &sym in litlen_lens.iter().chain([0u8].iter()) {
        let (code, len) = if sym < 13 {
            (sym as u32, 4)
        } else {
            (sym as u32 + 13, 5)
        };
        full_bw.write_huff(code, len);
    }
    for _ in 0..pad_to_byte {
        full_bw.write_huff(0, 1);
    }
    full_bw.write_huff(0b1_1111_1110, 9);
    full_bw.write(0, 16);
    let full = full_bw.finish();
    let mut out_idx2 = 0;
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&full, &mut out, &mut out_idx2)
            .0,
        DecompressResult::BadData
    );
}

#[test]
fn decodes_max_depth_15bit_litlen_and_offset_subtables() {
    // 15-bit litlen code with 11-bit literals, 15-bit subtable literal, match, and EOB.
    let mut ll = vec![0u8; 285];
    for (i, slot) in ll.iter_mut().enumerate().take(12) {
        *slot = (i + 1) as u8;
    }
    ll[12] = 13;
    ll[b'X' as usize] = 15;
    ll[256] = 15;
    ll[257] = 15;
    ll[284] = 15;

    // 15-bit offset code with subtable offsets at slots 0 (dist 1) and 15 (base 193 + 6 extra bits).
    let mut off = vec![0u8; 16];
    for (i, slot) in off.iter_mut().enumerate().skip(1).take(13) {
        *slot = i as u8;
    }
    off[14] = 14;
    off[0] = 15;
    off[15] = 15;

    let canon = |lens: &[u8]| -> Vec<(u32, u8)> {
        let mut counts = [0u32; 16];
        for &l in lens {
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1]) << 1;
            next[bits] = code;
        }
        lens.iter()
            .map(|&l| {
                if l == 0 {
                    (0, 0)
                } else {
                    let c = next[l as usize];
                    next[l as usize] += 1;
                    (c, l)
                }
            })
            .collect()
    };
    let ll_c = canon(&ll);
    let off_c = canon(&off);

    let stream = build_dynamic_stream(&ll, &off, |bw| {
        for _ in 0..3 {
            bw.write_huff(ll_c[10].0, ll_c[10].1 as u32);
        }
        bw.write_huff(ll_c[b'X' as usize].0, ll_c[b'X' as usize].1 as u32);
        for _ in 0..3 {
            bw.write_huff(ll_c[10].0, ll_c[10].1 as u32);
        }
        bw.write_huff(ll_c[284].0, ll_c[284].1 as u32);
        bw.write(30, 5); // length = 257
        bw.write_huff(off_c[0].0, off_c[0].1 as u32); // offset = 1
        bw.write_huff(ll_c[10].0, ll_c[10].1 as u32);
        bw.write_huff(ll_c[257].0, ll_c[257].1 as u32); // length = 3
        bw.write_huff(off_c[15].0, off_c[15].1 as u32);
        bw.write(7, 6); // offset = 200
        bw.write_huff(ll_c[256].0, ll_c[256].1 as u32); // 15-bit EOB
    });

    let mut expected = vec![0u8; 512];
    let expected_len = libdeflater::Decompressor::new()
        .deflate_decompress(&stream, &mut expected)
        .unwrap();
    expected.truncate(expected_len);

    for pad in [0usize, 15, 24, 32] {
        let mut s = stream.clone();
        s.resize(s.len() + pad, 0xFF);
        for extra_out in [0usize, 16, 276] {
            let mut out = vec![0u8; expected_len + extra_out];
            let (res, consumed, produced) = Decompressor::new().decompress(&s, &mut out);
            assert_eq!(res, DecompressResult::Success);
            assert_eq!(consumed, stream.len());
            assert_eq!(produced, expected_len);
            assert_eq!(&out[..produced], &expected[..]);
        }
    }

    for split in 0..=stream.len() {
        let mut dec = Decompressor::new();
        let mut out = vec![0u8; expected_len];
        let mut out_idx = 0;
        let (r1, c1, _) = dec.decompress_streaming(&stream[..split], &mut out, &mut out_idx);
        assert_ne!(r1, DecompressResult::BadData, "split={split}");
        if r1 != DecompressResult::Success {
            let (r2, _, _) = dec.decompress_streaming(&stream[c1..], &mut out, &mut out_idx);
            assert_eq!(r2, DecompressResult::Success, "split={split}");
        }
        assert_eq!(out_idx, expected_len);
        assert_eq!(out, expected);
    }
}

#[test]
fn rejects_incomplete_precode_and_unassigned_single_symbol_codewords() {
    // 1. Incomplete single-symbol precode tree (precode sym 18 has length 1, all others 0).
    let mut bw = BitWriter::new();
    bw.write(5, 3); // final dynamic block
    bw.write(0, 5); // 257 litlen
    bw.write(0, 5); // 1 offset
    bw.write(0, 4); // 4 precode lengths (syms 16, 17, 18, 0)
    bw.write(0, 3); // sym 16 = 0
    bw.write(0, 3); // sym 17 = 0
    bw.write(1, 3); // sym 18 = 1 (incomplete precode tree)
    bw.write(0, 3); // sym 0 = 0
    bw.write(0, 256);
    let incomplete_precode = bw.finish();
    assert!(
        libdeflater::Decompressor::new()
            .deflate_decompress(&incomplete_precode, &mut [0u8; 64])
            .is_err()
    );
    assert_eq!(
        Decompressor::new()
            .decompress(&incomplete_precode, &mut [0u8; 64])
            .0,
        DecompressResult::BadData
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&incomplete_precode, &mut [0u8; 64], &mut 0)
            .0,
        DecompressResult::BadData
    );

    // 2. Single-symbol litlen tree (only EOB = length 1): codeword 1 is unassigned and must fail.
    let mut litlen_eob_only = vec![0u8; 257];
    litlen_eob_only[256] = 1;
    for pad_bits in [0u32, 256] {
        let bad_litlen_cw1 = build_dynamic_stream(&litlen_eob_only, &[0u8], |bw| {
            bw.write_huff(1, 1); // unassigned codeword 1 (valid EOB is 0)
            bw.write(0, pad_bits);
        });
        assert_eq!(
            Decompressor::new()
                .decompress(&bad_litlen_cw1, &mut [0u8; 512])
                .0,
            DecompressResult::BadData,
            "one-shot single-sym litlen cw1 pad={pad_bits}"
        );
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&bad_litlen_cw1, &mut [0u8; 512], &mut 0)
                .0,
            DecompressResult::BadData,
            "streaming single-sym litlen cw1 pad={pad_bits}"
        );
    }

    // 3. Single-symbol offset tree (sym 0 = length 1): codeword 1 is unassigned and must fail.
    let mut litlen_match = vec![0u8; 258];
    litlen_match[b'A' as usize] = 1;
    litlen_match[256] = 2;
    litlen_match[257] = 2;
    for pad_bits in [0u32, 256] {
        let bad_off_cw1 = build_dynamic_stream(&litlen_match, &[1u8], |bw| {
            bw.write_huff(0, 1); // literal 'A'
            bw.write_huff(0b11, 2); // length 3 (sym 257)
            bw.write_huff(1, 1); // unassigned offset codeword 1 (valid sym 0 is 0)
            bw.write_huff(0b10, 2); // EOB
            bw.write(0, pad_bits);
        });
        assert_eq!(
            Decompressor::new()
                .decompress(&bad_off_cw1, &mut [0u8; 512])
                .0,
            DecompressResult::BadData,
            "one-shot single-sym offset cw1 pad={pad_bits}"
        );
        assert_eq!(
            Decompressor::new()
                .decompress_streaming(&bad_off_cw1, &mut [0u8; 512], &mut 0)
                .0,
            DecompressResult::BadData,
            "streaming single-sym offset cw1 pad={pad_bits}"
        );
    }
}

#[test]
fn streaming_reports_exact_consumed_before_trailing_bytes_and_masks_bitbuf() {
    let data: Vec<u8> = (0..256).map(|i| (i % 97) as u8).collect();
    for level in [0, 1, 6] {
        let mut comp = libdeflate::Compressor::new(level).unwrap();
        for payload in [&[][..], &data[..]] {
            let mut stream = comp.compress_deflate(payload).unwrap();
            let exact_len = stream.len();
            stream.extend_from_slice(&[0xFF; 32]);

            let mut dec = Decompressor::new();
            let mut out = vec![0u8; payload.len()];
            let mut out_idx = 0;
            let (res, consumed, produced) =
                dec.decompress_streaming(&stream, &mut out, &mut out_idx);
            assert_eq!(res, DecompressResult::Success, "level={level}");
            assert_eq!(
                consumed,
                exact_len,
                "level={level} payload_len={}",
                payload.len()
            );
            assert_eq!(produced, payload.len());
            assert_eq!(out, payload);
            assert_eq!(dec.bitbuf >> dec.bitsleft, 0);
        }
    }

    // Verify stale uncounted high bits from an unconsumed trailing byte do not leak across calls.
    let compressed = libdeflate::Compressor::new(6)
        .unwrap()
        .compress_deflate(b"hello world hello world hello world")
        .unwrap();
    let mut padded = compressed.clone();
    padded.extend_from_slice(&[0xFF; 16]);
    let mut dec = Decompressor::new();
    let mut out = vec![0u8; 64];
    let mut out_idx = 0;
    let (res, consumed, _) = dec.decompress_streaming(&padded, &mut out[..5], &mut out_idx);
    assert_eq!(res, DecompressResult::InsufficientSpace);
    assert!(dec.bitsleft < 64);
    assert_eq!(
        if dec.bitsleft == 0 {
            dec.bitbuf
        } else {
            dec.bitbuf >> dec.bitsleft
        },
        0,
        "stale uncounted bits leaked into bitbuf"
    );
    let (res2, consumed2, _) =
        dec.decompress_streaming(&compressed[consumed..], &mut out, &mut out_idx);
    assert_eq!(res2, DecompressResult::Success);
    assert_eq!(consumed + consumed2, compressed.len());
    assert_eq!(&out[..out_idx], b"hello world hello world hello world");
}

#[test]
fn truncated_stored_block_returns_bad_data_even_with_small_output() {
    // Final stored block claiming 1000 bytes, with only 2 payload bytes present.
    let truncated = [0x01, 0xE8, 0x03, 0x17, 0xFC, b'a', b'b'];
    let mut small_out = [0u8; 4];
    assert_eq!(
        Decompressor::new().decompress(&truncated, &mut small_out).0,
        DecompressResult::BadData
    );
}

#[test]
fn streaming_insufficient_space_does_not_overconsume_trailing_bytes() {
    let payloads: Vec<Vec<u8>> = vec![
        vec![b'A'],
        b"hello world".to_vec(),
        b"hello world hello world hello world".to_vec(),
        (0..256u32).map(|i| (i % 97) as u8).collect(),
        vec![b'Z'; 1024],
    ];
    let trailing = [0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];

    for level in [0, 1, 6, 10] {
        let mut comp = libdeflate::Compressor::new(level).unwrap();
        for payload in &payloads {
            let compressed = comp.compress_deflate(payload).unwrap();
            let exact_len = compressed.len();
            let mut padded = compressed.clone();
            padded.extend_from_slice(&trailing);

            for first_out in [0usize, 1, 2, 5, payload.len() - 1] {
                let first_out = first_out.min(payload.len() - 1);
                let mut dec = Decompressor::new();
                let mut out = vec![0u8; payload.len()];
                let mut out_idx = 0;

                let (r1, c1, _) =
                    dec.decompress_streaming(&padded, &mut out[..first_out], &mut out_idx);
                assert_eq!(
                    r1,
                    DecompressResult::InsufficientSpace,
                    "level={level} payload_len={} first_out={first_out}",
                    payload.len()
                );
                assert!(
                    c1 <= exact_len,
                    "over-consumed trailing bytes on InsufficientSpace: level={level} payload_len={} first_out={first_out} c1={c1} exact={exact_len}",
                    payload.len()
                );
                assert!(dec.bitsleft < 8);
                assert_eq!(dec.bitbuf >> dec.bitsleft, 0);

                let (r2, c2, _) =
                    dec.decompress_streaming(&padded[c1..], &mut out, &mut out_idx);
                assert_eq!(
                    r2,
                    DecompressResult::Success,
                    "level={level} payload_len={} first_out={first_out}",
                    payload.len()
                );
                assert_eq!(
                    c1 + c2,
                    exact_len,
                    "level={level} payload_len={} first_out={first_out}",
                    payload.len()
                );
                assert_eq!(out_idx, payload.len());
                assert_eq!(&out[..out_idx], payload.as_slice());
                assert_eq!(&padded[c1 + c2..], &trailing);
            }
        }
    }
}

#[test]
fn zlib_and_gzip_truncated_footers_and_short_invalid_headers() {
    // Short invalid headers must report BadData rather than ShortInput.
    assert_eq!(
        Decompressor::new()
            .decompress_zlib(&[0x00, 0x00, 0x00], &mut [0u8; 16])
            .0,
        DecompressResult::BadData
    );
    assert_eq!(
        Decompressor::new()
            .decompress_gzip(&[0x00; 10], &mut [0u8; 16])
            .0,
        DecompressResult::BadData
    );

    // Valid zlib/gzip streams missing any 1..=footer_len bytes of the footer must report ShortInput.
    let payloads: [&[u8]; 3] = [b"", b"A", b"hello world hello world"];
    for level in [0, 1, 6] {
        let mut comp = libdeflate::Compressor::new(level).unwrap();
        for payload in payloads {
            let z = comp.compress_zlib(payload).unwrap();
            for cut in 1..=4 {
                let mut out = vec![0u8; payload.len() + 64];
                let (res, _, _) = Decompressor::new().decompress_zlib(&z[..z.len() - cut], &mut out);
                assert_eq!(
                    res,
                    DecompressResult::ShortInput,
                    "zlib cut={cut} level={level} payload_len={}",
                    payload.len()
                );
            }
            if !payload.is_empty() {
                let mut small = vec![0u8; payload.len() - 1];
                let (res, _, _) =
                    Decompressor::new().decompress_zlib(&z[..z.len() - 1], &mut small);
                assert_eq!(
                    res,
                    DecompressResult::InsufficientSpace,
                    "zlib small out level={level} payload_len={}",
                    payload.len()
                );
            }

            let g = comp.compress_gzip(payload).unwrap();
            for cut in 1..=8 {
                let mut out = vec![0u8; payload.len() + 64];
                let (res, _, _) = Decompressor::new().decompress_gzip(&g[..g.len() - cut], &mut out);
                assert_eq!(
                    res,
                    DecompressResult::ShortInput,
                    "gzip cut={cut} level={level} payload_len={}",
                    payload.len()
                );
            }
            if !payload.is_empty() {
                let mut small = vec![0u8; payload.len() - 1];
                let (res, _, _) =
                    Decompressor::new().decompress_gzip(&g[..g.len() - 1], &mut small);
                assert_eq!(
                    res,
                    DecompressResult::InsufficientSpace,
                    "gzip small out level={level} payload_len={}",
                    payload.len()
                );
            }
        }
    }
}

#[test]
fn streaming_bad_data_is_sticky_and_reset_recovers() {
    use libdeflate::decompress::DecompressorState;

    // 1. Invalid block type 3 followed by a valid empty final static block.
    let mut bw_start = BitWriter::new();
    bw_start.write(0b111, 3); // BFINAL=1, BTYPE=3 (invalid)
    bw_start.write(0b011, 3); // BFINAL=1, BTYPE=1 (valid static)
    bw_start.write_huff(0, 7); // EOB
    let bad_start = bw_start.finish();

    // 2. Stored header with len != !nlen followed by a valid empty stored header.
    let bad_stored = [0x01u8, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF];

    // 3. Dynamic header with invalid all-zero litlen table followed by trailing bytes.
    let bad_dynamic = build_dynamic_stream(&vec![0u8; 257], &[1u8], |bw| bw.write(0, 64));

    // 4. Static block with out-of-bounds back-reference followed by EOB.
    let bad_body = static_match_stream(10, 3, 0, 0);

    let valid = libdeflate::Compressor::new(6)
        .unwrap()
        .compress_deflate(b"recovered after reset")
        .unwrap();

    for (name, input) in [
        ("start", bad_start.as_slice()),
        ("stored", bad_stored.as_slice()),
        ("dynamic", bad_dynamic.as_slice()),
        ("body", bad_body.as_slice()),
    ] {
        let mut dec = Decompressor::new();
        let mut out = vec![0u8; 64];
        let mut out_idx = 0;

        let (r1, c1, _) = dec.decompress_streaming(input, &mut out, &mut out_idx);
        assert_eq!(r1, DecompressResult::BadData, "{name}: first call");
        assert_eq!(dec.state, DecompressorState::Failed, "{name}: failed state");
        assert_eq!(dec.bitbuf, 0, "{name}: bitbuf cleared");
        assert_eq!(dec.bitsleft, 0, "{name}: bitsleft cleared");

        // Retrying on the remaining input must stay Failed and not skip corrupt data.
        let (r2, c2, p2) = dec.decompress_streaming(&input[c1..], &mut out, &mut out_idx);
        assert_eq!(
            (r2, c2, p2),
            (DecompressResult::BadData, 0, 0),
            "{name}: retry must stay BadData"
        );
        assert_eq!(dec.state, DecompressorState::Failed, "{name}: still Failed");

        // Even with a fresh valid stream, it stays Failed until reset().
        let mut out_idx2 = 0;
        assert_eq!(
            dec.decompress_streaming(&valid, &mut out, &mut out_idx2),
            (DecompressResult::BadData, 0, 0),
            "{name}: valid stream without reset must still fail"
        );

        // Explicit reset() allows decoding a new stream cleanly.
        dec.reset();
        assert_eq!(dec.state, DecompressorState::Start, "{name}: reset state");
        let (r3, c3, p3) = dec.decompress_streaming(&valid, &mut out, &mut out_idx2);
        assert_eq!(
            (r3, c3, p3),
            (DecompressResult::Success, valid.len(), b"recovered after reset".len()),
            "{name}: decode after reset"
        );
        assert_eq!(&out[..p3], b"recovered after reset");
    }
}

#[test]
fn one_shot_zlib_and_gzip_reset_streaming_state_on_early_error() {
    use libdeflate::decompress::DecompressorState;

    let partial = libdeflate::Compressor::new(6)
        .unwrap()
        .compress_deflate(b"partial streaming payload to dirty state")
        .unwrap();

    for (name, run) in [
        (
            "zlib short header",
            (|d: &mut Decompressor, out: &mut [u8]| d.decompress_zlib(&[0x78], out).0)
                as fn(&mut Decompressor, &mut [u8]) -> DecompressResult,
        ),
        ("zlib bad header", |d, out| {
            d.decompress_zlib(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00], out)
                .0
        }),
        ("zlib short overhead", |d, out| {
            d.decompress_zlib(&[0x78, 0x9C, 0x03], out).0
        }),
        ("gzip short header", |d, out| {
            d.decompress_gzip(&[0x1F, 0x8B], out).0
        }),
        ("gzip bad magic", |d, out| {
            d.decompress_gzip(&[0x00; 18], out).0
        }),
        ("gzip bad fhcrc", |d, out| {
            let mut bad = [0x1F, 0x8B, 8, 0x02, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            bad[10] = 0xFF;
            d.decompress_gzip(&bad, out).0
        }),
    ] {
        let mut dec = Decompressor::new();
        let mut out = vec![0u8; 64];
        let mut out_idx = 0;
        let (r_stream, _, _) = dec.decompress_streaming(&partial[..2], &mut out, &mut out_idx);
        assert_eq!(r_stream, DecompressResult::ShortInput, "{name}");
        assert_ne!(dec.state, DecompressorState::Start, "{name}");

        let res = run(&mut dec, &mut out);
        assert_ne!(res, DecompressResult::Success, "{name}");
        assert_eq!(dec.state, DecompressorState::Start, "{name}: state not reset");
        assert_eq!(dec.bitbuf, 0, "{name}: bitbuf not reset");
        assert_eq!(dec.bitsleft, 0, "{name}: bitsleft not reset");
    }
}

#[test]
fn one_shot_truncated_block_header_returns_short_input() {
    let mut out = [0u8; 64];

    // Empty raw DEFLATE input is truncated before the 3-bit block header.
    assert_eq!(
        Decompressor::new().decompress(&[], &mut out).0,
        DecompressResult::ShortInput
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&[], &mut out, &mut 0)
            .0,
        DecompressResult::ShortInput
    );

    // Valid non-final empty stored block followed by EOF (truncated before next block header).
    let non_final_only = [0x00u8, 0x00, 0x00, 0xFF, 0xFF];
    assert_eq!(
        Decompressor::new().decompress(&non_final_only, &mut out).0,
        DecompressResult::ShortInput
    );
    assert_eq!(
        Decompressor::new()
            .decompress_streaming(&non_final_only, &mut out, &mut 0)
            .0,
        DecompressResult::ShortInput
    );

    // Same inter-block truncation inside a zlib wrapper must also report ShortInput.
    let zlib_non_final_only = [0x78u8, 0x9C, 0x00, 0x00, 0x00, 0xFF, 0xFF];
    assert_eq!(
        Decompressor::new()
            .decompress_zlib(&zlib_non_final_only, &mut out)
            .0,
        DecompressResult::ShortInput
    );
}
