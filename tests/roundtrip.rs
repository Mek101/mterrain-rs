//! Round-trip integration tests for the MResource codec.

use mterrain_rs::{
    Compress, EncodeOptions, FileCompress, Format, decode, encode, encode_heightmap,
};

fn make_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 256) as u8).collect()
}

fn make_heightmap(width: u32, scale: f32) -> Vec<u8> {
    let mut out = Vec::new();
    for y in 0..width {
        for x in 0..width {
            let v = ((x * x + y * y) as f32).sqrt() * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[test]
fn roundtrip_raw_formats() {
    for format in [Format::L8, Format::R8, Format::Rgb8, Format::Rgba8] {
        let width = 16u32;
        let data = make_bytes((width * width) as usize * format.pixel_size());
        let encoded = encode(&data, format, Compress::None, FileCompress::None).unwrap();
        let decoded = decode(&encoded, false).unwrap();
        assert_eq!(decoded.format, format);
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.pixels, data, "format {format:?}");
    }
}

#[test]
fn roundtrip_qoi() {
    for format in [Format::Rgb8, Format::Rgba8] {
        let width = 16u32;
        let data = make_bytes((width * width) as usize * format.pixel_size());
        let encoded = encode(&data, format, Compress::Qoi, FileCompress::None).unwrap();
        let decoded = decode(&encoded, false).unwrap();
        assert_eq!(decoded.pixels, data, "QOI format {format:?}");
    }
}

#[test]
fn roundtrip_png() {
    for format in [Format::L8, Format::Rgb8, Format::Rgba8] {
        let width = 16u32;
        let data = make_bytes((width * width) as usize * format.pixel_size());
        let encoded = encode(&data, format, Compress::Png, FileCompress::None).unwrap();
        let decoded = decode(&encoded, false).unwrap();
        assert_eq!(decoded.pixels, data, "PNG format {format:?}");
    }
}

#[test]
fn roundtrip_file_compression() {
    let fc = FileCompress::Zstd;
    let width = 16u32;
    let format = Format::Rgba8;
    let data = make_bytes((width * width) as usize * format.pixel_size());
    let encoded = encode(&data, format, Compress::Qoi, fc).unwrap();
    let decoded = decode(&encoded, false).unwrap();
    assert_eq!(decoded.pixels, data, "file compression {fc:?}");
}

#[test]
fn roundtrip_heightmap_qtq() {
    let width = 32u32;
    let data = make_heightmap(width, 1.0);
    let options = EncodeOptions {
        accuracy: 0.02,
        compress_qtq: true,
        file_compress: FileCompress::None,
    };
    let encoded = encode_heightmap(&data, &options).unwrap();
    let decoded = decode(&encoded, false).unwrap();
    assert_eq!(decoded.format, Format::Rf);
    assert_eq!(decoded.width, width);
    let original: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let decoded_f = decoded.to_f32_vec().unwrap();
    for (a, b) in original.iter().zip(decoded_f.iter()) {
        assert!((a - b).abs() <= 0.02 + 1e-5, "expected {a}, got {b}");
    }
}

#[test]
fn roundtrip_heightmap_flatten() {
    // Large height range triggers FLATTEN OLS.
    let width = 32u32;
    let data = make_heightmap(width, 100.0);
    let options = EncodeOptions {
        accuracy: 0.5,
        compress_qtq: true,
        file_compress: FileCompress::None,
    };
    let encoded = encode_heightmap(&data, &options).unwrap();
    let decoded = decode(&encoded, false).unwrap();
    let original: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let decoded_f = decoded.to_f32_vec().unwrap();
    for (a, b) in original.iter().zip(decoded_f.iter()) {
        assert!((a - b).abs() <= 0.5 + 0.005, "expected {a}, got {b}");
    }
}

#[test]
fn roundtrip_heightmap_no_qtq() {
    let width = 16u32;
    let data = make_heightmap(width, 1.0);
    let options = EncodeOptions {
        accuracy: 0.02,
        compress_qtq: false,
        file_compress: FileCompress::None,
    };
    let encoded = encode_heightmap(&data, &options).unwrap();
    let decoded = decode(&encoded, false).unwrap();
    assert_eq!(decoded.pixels, data);
}

#[test]
fn roundtrip_heightmap_with_holes() {
    let width = 16u32;
    let mut data = make_heightmap(width, 1.0);
    // Inject NaN holes.
    data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    data[40..44].copy_from_slice(&f32::NAN.to_le_bytes());
    let options = EncodeOptions::default();
    let encoded = encode_heightmap(&data, &options).unwrap();
    let decoded = decode(&encoded, false).unwrap();
    let decoded_f = decoded.to_f32_vec().unwrap();
    assert!(decoded_f[0].is_nan());
    assert!(decoded_f[10].is_nan());
}

#[test]
fn roundtrip_two_plus_one() {
    let width = 16u32;
    let data = make_heightmap(width, 1.0);
    let options = EncodeOptions {
        compress_qtq: false,
        ..Default::default()
    };
    let encoded = encode_heightmap(&data, &options).unwrap();
    let decoded = decode(&encoded, true).unwrap();
    let new_width = width + 1;
    assert_eq!(decoded.pixels.len(), (new_width * new_width) as usize * 4);
    // Check that the right edge is duplicated.
    let decoded_f = decoded.to_f32_vec().unwrap();
    for y in 0..width {
        let left = decoded_f[(y * new_width + width - 1) as usize];
        let right = decoded_f[(y * new_width + width) as usize];
        assert_eq!(left, right);
    }
}

#[test]
fn roundtrip_heightmap_plus_one_input() {
    // Input width is 2^n + 1; encoder should drop the trailing edge.
    let width = 17u32; // 16 + 1
    let data = make_heightmap(width, 1.0);
    let options = EncodeOptions {
        compress_qtq: false,
        ..Default::default()
    };
    let encoded = encode_heightmap(&data, &options).unwrap();
    let decoded = decode(&encoded, false).unwrap();
    assert_eq!(decoded.width, 16);
    assert_eq!(decoded.pixels.len(), 16 * 16 * 4);
}

#[test]
fn roundtrip_heightmap_file_compression() {
    for fc in [FileCompress::Zstd] {
        let width = 16u32;
        let data = make_heightmap(width, 1.0);
        let options = EncodeOptions {
            accuracy: 0.02,
            compress_qtq: true,
            file_compress: fc,
        };
        let encoded = encode_heightmap(&data, &options).unwrap();
        let decoded = decode(&encoded, false).unwrap();
        let original: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let decoded_f = decoded.to_f32_vec().unwrap();
        for (a, b) in original.iter().zip(decoded_f.iter()) {
            assert!(
                (a - b).abs() <= 0.02 + 1e-5,
                "fc {fc:?}: expected {a}, got {b}"
            );
        }
    }
}

#[test]
fn heightmap_rejects_infinite_heights() {
    let width = 16u32;
    let mut data = make_heightmap(width, 1.0);
    data[0..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(encode_heightmap(&data, &EncodeOptions::default()).is_err());

    let mut data = make_heightmap(width, 1.0);
    data[4..8].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
    assert!(encode_heightmap(&data, &EncodeOptions::default()).is_err());
}

#[test]
fn reject_unknown_flags() {
    let data = make_bytes(16 * 16 * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    encoded[2] |= 0x40; // reserved flag bit
    assert!(decode(&encoded, false).is_err());
}

#[test]
fn reject_qoi_and_png_together() {
    let data = make_bytes(16 * 16 * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    encoded[2] |= 0x08 | 0x10; // QOI and PNG are mutually exclusive
    assert!(decode(&encoded, false).is_err());
}

#[test]
fn reject_flatten_without_qtq() {
    let data = make_heightmap(16, 1.0);
    let opts = EncodeOptions {
        compress_qtq: false,
        ..Default::default()
    };
    let mut encoded = encode_heightmap(&data, &opts).unwrap();
    encoded[2] |= 0x02; // FLATTEN without QTQ
    assert!(decode(&encoded, false).is_err());
}

#[test]
fn reject_non_power_of_two_width() {
    let data = make_bytes(16 * 16 * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    encoded[6] = 15;
    encoded[7] = 0;
    assert!(decode(&encoded, false).is_err());
}

#[test]
fn decode_rejects_wrong_declared_size() {
    let width = 16u32;
    let data = make_bytes((width * width) as usize * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    let wrong = (width * width * 4) + 4;
    encoded[8..12].copy_from_slice(&wrong.to_le_bytes());
    assert!(decode(&encoded, false).is_err());
}
