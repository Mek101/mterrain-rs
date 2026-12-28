//! Round-trip integration tests for the MResource codec.

use mterrain_rs::{
    Compress, DecodeOptions, EncodeOptions, FileCompress, Format, decode, encode, encode_heightmap,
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
        let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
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
        let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded.pixels, data, "QOI format {format:?}");
    }
}

#[test]
fn roundtrip_png() {
    for format in [Format::L8, Format::Rgb8, Format::Rgba8] {
        let width = 16u32;
        let data = make_bytes((width * width) as usize * format.pixel_size());
        let encoded = encode(&data, format, Compress::Png, FileCompress::None).unwrap();
        let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded.pixels, data, "PNG format {format:?}");
    }
}

#[test]
fn roundtrip_file_compression() {
    let fc = FileCompress::Zstd(3);
    let width = 16u32;
    let format = Format::Rgba8;
    let data = make_bytes((width * width) as usize * format.pixel_size());
    let encoded = encode(&data, format, Compress::Qoi, fc).unwrap();
    let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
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
    let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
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
    let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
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

fn decode_f32(encoded: &[u8]) -> Vec<f32> {
    decode(encoded, &DecodeOptions::default())
        .unwrap()
        .to_f32_vec()
        .unwrap()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn flatten_overflowing_slope_stays_finite() {
    let width = 16u32;
    let original: Vec<f32> = (0..width * width)
        .map(|i| 100_000.0 * (i % width) as f32)
        .collect();
    let options = EncodeOptions {
        accuracy: 1.0,
        ..EncodeOptions::default()
    };
    let decoded = decode_f32(&encode_heightmap(&f32_bytes(&original), &options).unwrap());
    for (a, b) in original.iter().zip(&decoded) {
        assert!(
            b.is_finite() && (a - b).abs() <= 1.0 + a.abs() * 1e-6,
            "{a} vs {b}"
        );
    }
}

#[test]
fn flatten_does_not_exceed_accuracy_with_large_planes() {
    // Plane values ~70_000 make f32 residual rounding coarser than 0.001.
    let width = 16u32;
    let mut original: Vec<f32> = (0..width * width)
        .map(|i| 1000.0 * (i % width) as f32 + 1000.0 * (i / width) as f32)
        .collect();
    original[0] = 0.001;
    for accuracy in [0.0f32, 0.001] {
        let options = EncodeOptions {
            accuracy,
            ..EncodeOptions::default()
        };
        let decoded = decode_f32(&encode_heightmap(&f32_bytes(&original), &options).unwrap());
        for (a, b) in original.iter().zip(&decoded) {
            let tol = accuracy + a.abs() * 2.0 * f32::EPSILON;
            assert!((a - b).abs() <= tol, "acc {accuracy}: {a} vs {b}");
        }
    }
}

#[test]
fn decode_enforces_output_budget() {
    // A flat 64x64 heightmap is tiny on the wire but 16 KiB decoded.
    let encoded =
        encode_heightmap(&f32_bytes(&vec![1.0; 64 * 64]), &EncodeOptions::default()).unwrap();
    let small = DecodeOptions {
        max_output_bytes: 4096,
    };
    assert!(matches!(
        decode(&encoded, &small),
        Err(mterrain_rs::Error::OutputTooLarge { .. })
    ));
    let exact = DecodeOptions {
        max_output_bytes: 64 * 64 * 4,
    };
    assert!(decode(&encoded, &exact).is_ok());
}

#[test]
fn roundtrip_heightmap_1x1() {
    let decoded =
        decode_f32(&encode_heightmap(&f32_bytes(&[42.5]), &EncodeOptions::default()).unwrap());
    assert_eq!(decoded, vec![42.5]);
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
    let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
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
    let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
    let decoded_f = decoded.to_f32_vec().unwrap();
    assert!(decoded_f[0].is_nan());
    assert!(decoded_f[10].is_nan());
}

#[test]
fn heightmap_rejects_two_plus_one_width() {
    // Input width is 2^n + 1; the encoder requires a power of two.
    let width = 17u32; // 16 + 1
    let data = make_heightmap(width, 1.0);
    let options = EncodeOptions {
        compress_qtq: false,
        ..Default::default()
    };
    assert!(encode_heightmap(&data, &options).is_err());
}

#[test]
fn roundtrip_heightmap_file_compression() {
    for fc in [FileCompress::Zstd(3)] {
        let width = 16u32;
        let data = make_heightmap(width, 1.0);
        let options = EncodeOptions {
            accuracy: 0.02,
            compress_qtq: true,
            file_compress: fc,
        };
        let encoded = encode_heightmap(&data, &options).unwrap();
        let decoded = decode(&encoded, &DecodeOptions::default()).unwrap();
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
    assert!(decode(&encoded, &DecodeOptions::default()).is_err());
}

#[test]
fn reject_qoi_and_png_together() {
    let data = make_bytes(16 * 16 * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    encoded[2] |= 0x08 | 0x10; // QOI and PNG are mutually exclusive
    assert!(decode(&encoded, &DecodeOptions::default()).is_err());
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
    assert!(decode(&encoded, &DecodeOptions::default()).is_err());
}

#[test]
fn reject_non_power_of_two_width() {
    let data = make_bytes(16 * 16 * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    encoded[6] = 15;
    encoded[7] = 0;
    assert!(decode(&encoded, &DecodeOptions::default()).is_err());
}

#[test]
fn decode_rejects_wrong_declared_size() {
    let width = 16u32;
    let data = make_bytes((width * width) as usize * 4);
    let mut encoded = encode(&data, Format::Rgba8, Compress::None, FileCompress::None).unwrap();
    let wrong = (width * width * 4) + 4;
    encoded[8..12].copy_from_slice(&wrong.to_le_bytes());
    assert!(decode(&encoded, &DecodeOptions::default()).is_err());
}
