use libdeflate::{Compressor, Decompressor};

#[test]
fn test_stored_blocks_sizes_and_flush_modes() {
    use libdeflate::compress::{CompressResult, Compressor, FlushMode};
    use std::mem::MaybeUninit;

    let mut compressor = Compressor::new(0);
    for size in [0, 65535, 65536, 256 * 1024 + 1, 1024 * 1024] {
        let data: Vec<u8> = (0..size).map(|i| i as u8).collect();
        for mode in [FlushMode::None, FlushMode::Sync, FlushMode::Finish] {
            let mut output =
                vec![MaybeUninit::uninit(); Compressor::deflate_compress_bound(size) + 5];
            let (result, written, bits) = compressor.compress(&data, &mut output, mode);
            assert_eq!(result, CompressResult::Success);
            assert_eq!(bits, 0);
            let (_, expected) = compressor.compress_to_size(&data, mode == FlushMode::Finish);
            assert_eq!(
                written,
                expected + if mode == FlushMode::Sync { 5 } else { 0 }
            );
            // SAFETY: successful compression initialized `written` bytes.
            let mut compressed = unsafe {
                std::slice::from_raw_parts(output.as_ptr().cast::<u8>(), written).to_vec()
            };
            if mode != FlushMode::Finish {
                compressed.extend_from_slice(&[1, 0, 0, 255, 255]);
            }
            let mut decoded = vec![0; size];
            assert_eq!(
                libdeflater::Decompressor::new()
                    .deflate_decompress(&compressed, &mut decoded)
                    .unwrap(),
                size
            );
            assert_eq!(decoded, data);
            if written > 0 {
                assert_eq!(
                    compressor
                        .compress(&data, &mut output[..written - 1], mode)
                        .0,
                    CompressResult::InsufficientSpace
                );
            }
        }
    }
}

#[test]
fn test_parallel_deflate_1mb() {
    let size = 1024 * 1024;
    let mut data = Vec::with_capacity(size);
    for i in 0..size {
        data.push((i % 256) as u8);
    }

    let mut compressor = Compressor::new(6).unwrap();
    let mut decompressor = Decompressor::new();

    let compressed = compressor.compress_deflate(&data).unwrap();
    assert!(!compressed.is_empty());

    let decompressed = decompressor.decompress_deflate(&compressed, size).unwrap();

    assert_eq!(decompressed, data);
}

#[test]
fn test_parallel_deflate_boundary() {
    // 256KB + 1 byte
    let size = 256 * 1024 + 1;
    let mut data = Vec::with_capacity(size);
    for i in 0..size {
        data.push((i % 256) as u8);
    }

    let mut compressor = Compressor::new(6).unwrap();
    let mut decompressor = Decompressor::new();

    let compressed = compressor.compress_deflate(&data).unwrap();
    assert!(!compressed.is_empty());

    let decompressed = decompressor.decompress_deflate(&compressed, size).unwrap();
    assert_eq!(decompressed, data);
}

#[test]
fn test_parallel_deflate_large() {
    // 10MB
    let size = 10 * 1024 * 1024;
    let mut data = Vec::with_capacity(size);
    for i in 0..size {
        data.push((i % 256) as u8);
    }

    let mut compressor = Compressor::new(6).unwrap();
    let mut decompressor = Decompressor::new();

    let compressed = compressor.compress_deflate(&data).unwrap();
    assert!(!compressed.is_empty());

    let decompressed = decompressor.decompress_deflate(&compressed, size).unwrap();
    assert_eq!(decompressed, data);
}

#[test]
fn test_parallel_zlib_large() {
    let size = 5 * 1024 * 1024;
    let mut data = Vec::with_capacity(size);
    for i in 0..size {
        data.push((i.wrapping_mul(3) % 251) as u8);
    }

    let mut compressor = Compressor::new(6).unwrap();
    let mut decompressor = Decompressor::new();

    let compressed = compressor.compress_zlib(&data).unwrap();
    assert!(!compressed.is_empty());

    let decompressed = decompressor.decompress_zlib(&compressed, size).unwrap();
    assert_eq!(decompressed, data);
}

#[test]
fn test_parallel_gzip_large() {
    let size = 5 * 1024 * 1024;
    let mut data = Vec::with_capacity(size);
    for i in 0..size {
        data.push((i.wrapping_mul(7) % 251) as u8);
    }

    let mut compressor = Compressor::new(6).unwrap();
    let mut decompressor = Decompressor::new();

    let compressed = compressor.compress_gzip(&data).unwrap();
    assert!(!compressed.is_empty());

    let decompressed = decompressor.decompress_gzip(&compressed, size).unwrap();
    assert_eq!(decompressed, data);
}

#[test]
fn test_parallel_insufficient_space() {
    let size = 1024 * 1024; // 1MB, triggers parallel
    let mut data = Vec::with_capacity(size);
    for i in 0..size {
        data.push((i % 256) as u8);
    }

    let mut compressor = Compressor::new(6).unwrap();

    // Provide a buffer that is too small
    let mut output = vec![0u8; 100]; // Definitely too small

    let result = compressor.compress_deflate_into(&data, &mut output);
    assert!(result.is_err());
    // We expect "Insufficient space" or similar error
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("Insufficient space")
            || err.to_string().contains("Compression failed")
    );
}

#[test]
fn test_parallel_flush_none_preserves_valid_bits() {
    use libdeflate::compress::{CompressResult, Compressor as RawCompressor, FlushMode};
    use std::mem::MaybeUninit;

    let size = 256 * 1024 + 17;
    let data: Vec<u8> = (0..size)
        .map(|i: usize| (i.wrapping_mul(31) % 251) as u8)
        .collect();
    let mut comp = RawCompressor::new(1);
    let mut out = vec![MaybeUninit::uninit(); RawCompressor::deflate_compress_bound(size) + 16];
    let (res, written, valid_bits) = comp.compress(&data, &mut out, FlushMode::None);
    assert_eq!(res, CompressResult::Success);
    assert!(valid_bits < 8);

    // Append a final static empty block right after `valid_bits` of the last byte.
    let mut stream =
        unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), written).to_vec() };
    let mut bitbuf = 0u32;
    let mut bitcount = valid_bits;
    if bitcount > 0 {
        bitbuf = stream.pop().unwrap() as u32 & ((1u32 << bitcount) - 1);
    }
    bitbuf |= 3u32 << bitcount; // BFINAL=1, BTYPE=01 (static)
    bitcount += 10; // + 7-bit EOB (0)
    while bitcount > 0 {
        stream.push((bitbuf & 0xFF) as u8);
        bitbuf >>= 8;
        bitcount = bitcount.saturating_sub(8);
    }

    let mut decoded = vec![0u8; size];
    assert_eq!(
        libdeflater::Decompressor::new()
            .deflate_decompress(&stream, &mut decoded)
            .unwrap(),
        size
    );
    assert_eq!(decoded, data);
}

#[test]
fn test_near_optimal_multiblock_roundtrip() {
    // Alternating compressible/incompressible sections trigger block splits below 32 KiB.
    let mut data = Vec::with_capacity(90_000);
    for i in 0..10_000u32 {
        data.push(b'a' + (i % 4) as u8);
    }
    let mut s = 0x1234_5678u32;
    for _ in 0..12_000 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        data.push((s >> 24) as u8);
    }
    for i in 0..20_000u32 {
        data.push((i % 7) as u8);
    }
    for _ in 0..12_000 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        data.push((s >> 24) as u8);
    }
    for i in 0..36_000u32 {
        data.push(b'A' + (i % 3) as u8);
    }

    let mut comp = Compressor::new(10).unwrap();
    let compressed = comp.compress_deflate(&data).unwrap();
    let mut decoded = vec![0u8; data.len()];
    assert_eq!(
        libdeflater::Decompressor::new()
            .deflate_decompress(&compressed, &mut decoded)
            .unwrap(),
        data.len()
    );
    assert_eq!(decoded, data);

    let mut raw = libdeflate::compress::Compressor::new(10);
    let (res, est) = raw.compress_to_size(&data, true);
    assert_eq!(res, libdeflate::compress::CompressResult::Success);
    assert!(est > 0);
}

#[test]
fn test_parallel_compress_to_size_exact_match() {
    use libdeflate::compress::{CompressResult, Compressor as RawCompressor, FlushMode};
    use std::mem::MaybeUninit;

    for size in [384 * 1024 + 17, 500 * 1024] {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let words: [&[u8]; 8] = [
            b"deflate ", b"huffman ", b"window ", b"stream ", b"block ", b"offset ", b"length ",
            b"match\n",
        ];
        let mut data = Vec::with_capacity(size);
        while data.len() < size {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let w = words[(rng as usize) & 7];
            let take = w.len().min(size - data.len());
            data.extend_from_slice(&w[..take]);
        }

        let bound = RawCompressor::deflate_compress_bound(size) + 64;
        let mut out = vec![MaybeUninit::uninit(); bound];
        for level in 0..=12 {
            let mut c1 = RawCompressor::new(level);
            let (res1, actual, _) = c1.compress(&data, &mut out, FlushMode::Finish);
            assert_eq!(res1, CompressResult::Success);

            let mut c2 = RawCompressor::new(level);
            let (res2, estimated) = c2.compress_to_size(&data, true);
            assert_eq!(res2, CompressResult::Success);
            assert_eq!(
                actual, estimated,
                "size={size} level={level}: compress={actual} vs compress_to_size={estimated}"
            );
        }
    }
}

#[test]
fn test_parallel_flush_none_above_threshold() {
    use libdeflate::compress::{CompressResult, Compressor as RawCompressor, FlushMode};
    use std::mem::MaybeUninit;

    let size = 384 * 1024 + 17;
    let data: Vec<u8> = (0..size)
        .map(|i: usize| (i.wrapping_mul(31) % 251) as u8)
        .collect();
    let mut comp = RawCompressor::new(1);
    let mut out = vec![MaybeUninit::uninit(); RawCompressor::deflate_compress_bound(size) + 64];
    let (res, written, valid_bits) = comp.compress(&data, &mut out, FlushMode::None);
    assert_eq!(res, CompressResult::Success);
    assert!(valid_bits < 8);

    let mut stream =
        unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), written).to_vec() };
    let mut bitbuf = 0u32;
    let mut bitcount = valid_bits;
    if bitcount > 0 {
        bitbuf = stream.pop().unwrap() as u32 & ((1u32 << bitcount) - 1);
    }
    bitbuf |= 3u32 << bitcount;
    bitcount += 10;
    while bitcount > 0 {
        stream.push((bitbuf & 0xFF) as u8);
        bitbuf >>= 8;
        bitcount = bitcount.saturating_sub(8);
    }

    let mut decoded = vec![0u8; size];
    assert_eq!(
        libdeflater::Decompressor::new()
            .deflate_decompress(&stream, &mut decoded)
            .unwrap(),
        size
    );
    assert_eq!(decoded, data);
}

