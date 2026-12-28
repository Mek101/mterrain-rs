//! QTQ accuracy contract and decoder-compatibility tests.

use std::io::Cursor;

use mterrain_rs::{
    EncodeOptions, FileCompress, TileOptions, TileReader, TileWriter, decode, encode_heightmap_f32,
};

/// Small deterministic PRNG (xorshift64*), so the tests need no dependency.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// A random terrain: a few octaves of sines over a slope, plus noise, flat
/// plateaus and optional holes.
fn terrain(rng: &mut Rng, width: u32, amplitude: f32, holes: bool) -> Vec<f32> {
    let octaves: Vec<(f32, f32, f32, f32)> = (0..4)
        .map(|i| {
            let f = 0.01 * 2f32.powi(i);
            (
                rng.range(0.5, 1.5) * f,
                rng.range(0.5, 1.5) * f,
                rng.range(0.0, 6.3),
                amplitude / 2f32.powi(i),
            )
        })
        .collect();
    let (sx, sy) = (rng.range(-0.5, 0.5), rng.range(-0.5, 0.5));
    let base = rng.range(-500.0, 500.0);
    let noise = amplitude * 0.01;
    (0..width * width)
        .map(|i| {
            let (x, y) = ((i % width) as f32, (i / width) as f32);
            if holes && rng.unit() < 0.02 {
                return f32::NAN;
            }
            let mut v = base + sx * x + sy * y;
            for &(fx, fy, phase, amp) in &octaves {
                v += amp * (fx * x + phase).sin() * (fy * y - phase).cos();
            }
            // Plateaus exercise FLAT blocks.
            if (x as u32 / 16 + y as u32 / 16).is_multiple_of(5) {
                v = (v / 4.0).round() * 4.0;
            } else {
                v += rng.range(-noise, noise);
            }
            v
        })
        .collect()
}

/// Allowed error: the accuracy plus f32 rounding of the reconstruction.
fn tolerance(accuracy: f32, v: f32) -> f32 {
    accuracy + 8.0 * f32::EPSILON * v.abs().max(1.0)
}

struct Stats {
    max_excess: f32,
    mean_error: f64,
}

fn check(original: &[f32], decoded: &[f32], accuracy: f32, ctx: &str) -> Stats {
    assert_eq!(original.len(), decoded.len(), "{ctx}");
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut max_excess = f32::NEG_INFINITY;
    for (i, (&a, &b)) in original.iter().zip(decoded).enumerate() {
        if a.is_nan() {
            assert!(b.is_nan(), "{ctx}: pixel {i} should be a hole, got {b}");
            continue;
        }
        let err = b - a;
        assert!(
            err.abs() <= tolerance(accuracy, a),
            "{ctx}: pixel {i} error {err} exceeds accuracy {accuracy} (input {a}, got {b})"
        );
        max_excess = max_excess.max(err.abs() / accuracy.max(f32::MIN_POSITIVE));
        sum += f64::from(err);
        n += 1;
    }
    Stats {
        max_excess,
        mean_error: if n == 0 { 0.0 } else { sum / n as f64 },
    }
}

#[test]
fn qtq_error_is_within_accuracy_and_unbiased() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut bias_sum = 0.0f64;
    let mut cases = 0u32;
    for &width in &[16u32, 64, 128] {
        for &accuracy in &[0.001f32, 0.02, 0.1, 0.5, 3.0] {
            for &amplitude in &[0.05f32, 5.0, 300.0] {
                for holes in [false, true] {
                    let data = terrain(&mut rng, width, amplitude, holes);
                    let options = EncodeOptions {
                        accuracy,
                        compress_qtq: true,
                        file_compress: FileCompress::None,
                    };
                    let encoded = encode_heightmap_f32(&data, &options).unwrap();
                    let decoded = decode(&encoded, &mterrain_rs::DecodeOptions::default())
                        .unwrap()
                        .to_f32_vec()
                        .unwrap();
                    let ctx =
                        format!("width {width} acc {accuracy} amplitude {amplitude} holes {holes}");
                    let stats = check(&data, &decoded, accuracy, &ctx);
                    let bias = stats.mean_error / f64::from(accuracy);
                    // A single coarse case has few blocks, so allow some noise.
                    assert!(
                        bias.abs() < 0.2,
                        "{ctx}: mean error {} is biased (max |err|/acc {})",
                        stats.mean_error,
                        stats.max_excess
                    );
                    bias_sum += bias;
                    cases += 1;
                }
            }
        }
    }
    // Truncating quantization biased every case downward by roughly
    // 0.3-0.5 accuracy; rounding must average out.
    let mean_bias = bias_sum / f64::from(cases);
    assert!(mean_bias.abs() < 0.02, "mean normalized bias {mean_bias}");
}

#[test]
fn zero_accuracy_is_lossless() {
    let mut rng = Rng(42);
    let data = terrain(&mut rng, 64, 50.0, true);
    let options = EncodeOptions {
        accuracy: 0.0,
        ..Default::default()
    };
    let decoded = decode(
        &encode_heightmap_f32(&data, &options).unwrap(),
        &mterrain_rs::DecodeOptions::default(),
    )
    .unwrap()
    .to_f32_vec()
    .unwrap();
    // FLATTEN subtracts and re-adds a plane in f32, so allow rounding only.
    check(&data, &decoded, 0.0, "lossless");
}

#[test]
fn tiny_accuracy_on_near_flat_data_decodes() {
    // Root range below the decoder's 1e-5 collapse threshold but above the
    // accuracy: upstream emitted a header the decoder rejects.
    let mut data = vec![100.0f32; 16 * 16];
    data[3] = 100.000_01;
    for accuracy in [1e-12f32, 1e-7, 0.0] {
        let options = EncodeOptions {
            accuracy,
            ..Default::default()
        };
        let encoded = encode_heightmap_f32(&data, &options).unwrap();
        let decoded = decode(&encoded, &mterrain_rs::DecodeOptions::default())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        check(&data, &decoded, accuracy, &format!("acc {accuracy}"));
    }
}

#[test]
fn collapsed_root_within_accuracy() {
    // Root range below 1e-5 and below the accuracy: everything decodes at
    // the root minimum.
    let mut data = vec![7.0f32; 32 * 32];
    data[100] = 7.000_005;
    data[200] = f32::NAN;
    let options = EncodeOptions::default();
    let decoded = decode(
        &encode_heightmap_f32(&data, &options).unwrap(),
        &mterrain_rs::DecodeOptions::default(),
    )
    .unwrap()
    .to_f32_vec()
    .unwrap();
    check(&data, &decoded, options.accuracy, "collapsed");
}

#[test]
fn small_heightmaps_with_large_range_encode() {
    for width in [2u32, 4, 8] {
        let data: Vec<f32> = (0..width * width).map(|i| i as f32 * 7.0).collect();
        let options = EncodeOptions::default();
        let encoded = encode_heightmap_f32(&data, &options).unwrap();
        let decoded = decode(&encoded, &mterrain_rs::DecodeOptions::default())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        check(&data, &decoded, options.accuracy, &format!("width {width}"));
    }
}

#[test]
fn tiles_honor_accuracy() {
    let mut rng = Rng(7);
    let (w, h) = (96u32, 80u32);
    let accuracy = 0.05;
    let data = terrain(&mut rng, w.max(h), 40.0, true);
    let at = |x: u32, y: u32| data[(y * w.max(h) + x) as usize];
    // 32-pixel tiles with a 2-pixel halo: a 30-sample core, one halo sample
    // on each side.
    let opts = TileOptions {
        stored_side: 32,
        border: 2,
        accuracy,
        lod_count: Some(1),
        ..Default::default()
    };
    let mut writer = TileWriter::new(Cursor::new(Vec::new()), w, h, opts).unwrap();
    let meta = *writer.metadata();
    let mut expected = Vec::new();
    for ty in 0..meta.count_y {
        for tx in 0..meta.count_x {
            let tile: Vec<f32> = (0..32 * 32)
                .map(|i| {
                    let x = i64::from(tx * 30 + i % 32) - 1;
                    let y = i64::from(ty * 30 + i / 32) - 1;
                    if x >= 0 && y >= 0 && x < i64::from(w) && y < i64::from(h) {
                        at(x as u32, y as u32)
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            let encoded = writer.encoder().unwrap().encode_f32(&tile).unwrap();
            writer.add_tile_at(0, tx, ty, encoded).unwrap();
            expected.push(((tx, ty), tile));
        }
    }
    let table = writer.finish().unwrap().into_inner();
    let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
    for ((tx, ty), tile) in expected {
        let decoded = reader.read_tile(0, tx, ty).unwrap().to_f32_vec();
        check(&tile, &decoded, accuracy, &format!("tile ({tx},{ty})"));

        // The node bound covers the decoded mesh samples (core + edge).
        let (lo, hi) = reader.bounds().get(0, tx, ty).unwrap();
        for y in 1..=31 {
            for &v in &decoded[y * 32 + 1..=y * 32 + 31] {
                assert!(
                    v.is_nan() || (lo <= v && v <= hi),
                    "tile ({tx},{ty}): {v} outside bound [{lo}, {hi}]"
                );
            }
        }
    }
}

/// Payloads written by the upstream-derived encoder before the QTQ encoder
/// rewrite. The decoder must keep producing bit-identical output for them.
#[test]
fn golden_payloads_decode_bit_exactly() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");
    for name in ["qtq_flatten_holes_16", "qtq_small_range_32", "qtq_flat_8"] {
        let payload = std::fs::read(format!("{dir}/{name}.mres")).unwrap();
        let expected = std::fs::read(format!("{dir}/{name}.f32")).unwrap();
        let decoded = decode(&payload, &mterrain_rs::DecodeOptions::default()).unwrap();
        assert_eq!(decoded.pixels, expected, "{name}");
    }
}
