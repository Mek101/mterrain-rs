//! LOD resampler benchmarks: full-grid `resample` and per-tile
//! `TileGeometry::resample_tile` / `resample_tile_window` on a synthetic
//! terrain, with and without NaN holes.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use mterrain_rs::{GridWindow, TileGeometry, pad, resample};

const SIDE: u32 = 4096;

/// Deterministic integer hash in [0, 1).
fn hash01(x: u32, y: u32, seed: u32) -> f32 {
    let mut h =
        x.wrapping_mul(0x8DA6_B343) ^ y.wrapping_mul(0xD816_3841) ^ seed.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1_E995);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Synthetic terrain: a few octaves of sines plus hash noise. `hole_fraction`
/// of 32x32 blocks are NaN.
fn terrain(side: u32, hole_fraction: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let hole = hash01(x / 32, y / 32, 7) < hole_fraction;
            let v = if hole {
                f32::NAN
            } else {
                let (fx, fy) = (x as f32, y as f32);
                let mut v = 0.0;
                let mut amp = 400.0;
                let mut freq = 0.002;
                for _ in 0..5 {
                    v += amp * (fx * freq).sin() * (fy * freq * 1.3).cos();
                    amp *= 0.5;
                    freq *= 2.1;
                }
                v + 2.0 * hash01(x, y, 1)
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn window(data: &[u8], w: u32, h: u32, b: (i64, i64, i64, i64)) -> Vec<u8> {
    let (x0, x1, y0, y1) = b;
    let mut out = Vec::with_capacity(((x1 - x0) * (y1 - y0) * 4) as usize);
    let nan = f32::NAN.to_le_bytes();
    for y in y0..y1 {
        for x in x0..x1 {
            if x >= 0 && y >= 0 && x < w as i64 && y < h as i64 {
                let i = (y as usize * w as usize + x as usize) * 4;
                out.extend_from_slice(&data[i..i + 4]);
            } else {
                out.extend_from_slice(&nan);
            }
        }
    }
    out
}

fn bench(c: &mut Criterion) {
    for (holes_label, holes) in [("solid", 0.0f32), ("holes10", 0.1)] {
        let data = terrain(SIDE, holes);

        // Full-grid path: pad level 0, then resample it to each level grid.
        let mut full = c.benchmark_group(format!("full/{holes_label}"));
        full.sample_size(10);
        for (stored0, border, lods) in [(256u32, 4u8, &[1u8, 3, 5][..]), (64, 4, &[1, 3])] {
            let logical0 = stored0 - border as u32;
            let count = SIDE.div_ceil(logical0);
            let pw = count * logical0;
            let padded = pad(&data, SIDE, SIDE, pw, pw).unwrap();
            for &lod in lods {
                let logical = (stored0 >> lod) - border as u32;
                let gw = count * logical;
                full.bench_with_input(
                    BenchmarkId::new(format!("{stored0}b{border}"), format!("lod{lod}")),
                    &lod,
                    |b, _| b.iter(|| resample(black_box(&padded), pw, pw, gw, gw).unwrap()),
                );
            }
        }
        full.finish();

        // Per-tile path: an 8x8 block of tiles of a 256/4 table.
        let geom = TileGeometry::new(256, 4);
        let mut tiles = c.benchmark_group(format!("tiles8x8/{holes_label}"));
        tiles.sample_size(10);
        for lod in [1u8, 3, 5] {
            tiles.bench_with_input(
                BenchmarkId::new("resample_tile", format!("lod{lod}")),
                &lod,
                |b, &lod| {
                    b.iter(|| {
                        for ty in 4..12 {
                            for tx in 4..12 {
                                black_box(
                                    geom.resample_tile(&data, SIDE, SIDE, tx, ty, lod).unwrap(),
                                );
                            }
                        }
                    })
                },
            );

            let windows: Vec<_> = (4..12u32)
                .flat_map(|ty| (4..12u32).map(move |tx| (tx, ty)))
                .map(|(tx, ty)| {
                    let b = geom.source_bounds(tx, ty, lod).unwrap();
                    (tx, ty, b, window(&data, SIDE, SIDE, b))
                })
                .collect();
            tiles.bench_with_input(
                BenchmarkId::new("resample_tile_window", format!("lod{lod}")),
                &lod,
                |b, &lod| {
                    b.iter(|| {
                        for (tx, ty, (x0, x1, y0, y1), win) in &windows {
                            let w = GridWindow {
                                data: win,
                                x0: *x0,
                                y0: *y0,
                                width: (x1 - x0) as u32,
                                height: (y1 - y0) as u32,
                            };
                            black_box(geom.resample_tile_window(w, *tx, *ty, lod).unwrap());
                        }
                    })
                },
            );
        }
        tiles.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
