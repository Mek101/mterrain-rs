//! Measure what parent-residual level-0 tiles save.
//!
//! ```text
//! cargo run --release --example parent_lod -- [grid.f32 width height]
//! ```
//!
//! `grid.f32` holds `width * height` little-endian f32 heights (NaN = hole).
//! Without arguments a synthetic terrain is used, which only shows that the
//! pipeline works: decide with real data.

use std::io::Cursor;
use std::time::{Duration, Instant};

use mterrain_rs::{TileGeometry, TileOptions, TileReader, TileWriter};

const ACCURACIES: [f32; 7] = [0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0];

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

struct Grid {
    data: Vec<u8>,
    width: u32,
    height: u32,
}

struct Report {
    /// Stored record bytes per level.
    bytes: [u64; 2],
    dependent: usize,
    level0_tiles: usize,
    encode: Duration,
    decode: Duration,
    max_error: f32,
}

fn synthetic() -> Grid {
    let side = 1025u32;
    let data = (0..side)
        .flat_map(|y| (0..side).map(move |x| (x as f32, y as f32)))
        .map(|(x, y)| {
            300.0 * (x / 211.0).sin() * (y / 173.0).cos()
                + 25.0 * (x / 31.0 + y / 47.0).sin()
                + 0.05 * (x * 1.7).sin() * (y * 2.3).sin()
        })
        .flat_map(f32::to_le_bytes)
        .collect();
    Grid {
        data,
        width: side,
        height: side,
    }
}

fn load() -> AnyResult<Grid> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => Ok(synthetic()),
        [path, width, height] => Ok(Grid {
            data: std::fs::read(path)?,
            width: width.parse()?,
            height: height.parse()?,
        }),
        _ => Err("usage: parent_lod [grid.f32 width height]".into()),
    }
}

fn run(grid: &Grid, options: TileOptions) -> AnyResult<Report> {
    let geometry = TileGeometry::new(options.stored_side, options.border);
    let mut writer = TileWriter::new(Cursor::new(Vec::new()), grid.width, grid.height, options)?;
    let mut encoder = writer.encoder()?;
    let meta = *writer.metadata();
    if meta.lod_count < 2 {
        return Err("the grid needs more than one tile".into());
    }
    let tile =
        |lod, tx, ty| geometry.resample_tile(&grid.data, grid.width, grid.height, tx, ty, lod);

    let mut encode = Duration::ZERO;
    let (count_x, count_y) = meta.level_counts(1);
    for py in 0..count_y {
        for px in 0..count_x {
            let samples = tile(1, px, py)?;
            let start = Instant::now();
            let encoded = encoder.encode_bytes(&samples)?;
            let parent = encoder.decode_parent(&encoded)?;
            encode += start.elapsed();
            for (tx, ty) in meta.children(1, px, py) {
                let samples = tile(0, tx, ty)?;
                let start = Instant::now();
                let child = encoder.encode_child_bytes(&samples, tx, ty, &parent)?;
                encode += start.elapsed();
                writer.add_tile_at(0, tx, ty, child)?;
            }
            writer.add_tile_at(1, px, py, encoded)?;
        }
    }

    let table = writer.finish()?.into_inner();
    let mut reader = TileReader::open(Cursor::new(table), true)?;
    let mut report = Report {
        bytes: [0; 2],
        dependent: 0,
        level0_tiles: 0,
        encode,
        decode: Duration::ZERO,
        max_error: 0.0,
    };
    for lod in 0..2u8 {
        for info in reader.level_tiles(lod)? {
            report.bytes[usize::from(lod)] += info.stored_bytes;
            report.dependent += usize::from(info.parent_dependent);
            report.level0_tiles += usize::from(lod == 0);

            // A cold read: a dependent tile reads and decodes its parent too.
            let start = Instant::now();
            let decoded = reader.read_tile(lod, info.tile_x, info.tile_y)?;
            report.decode += start.elapsed();

            let source = tile(lod, info.tile_x, info.tile_y)?;
            for (a, b) in source.as_chunks::<4>().0.iter().zip(decoded.to_f32_vec()) {
                // f32::max ignores the NaN of a hole.
                report.max_error = report.max_error.max((f32::from_le_bytes(*a) - b).abs());
            }
        }
    }
    Ok(report)
}

fn main() -> AnyResult<()> {
    let grid = load()?;
    println!("{}x{} samples, two levels", grid.width, grid.height);
    println!(
        "{:>8} {:>6} {:>11} {:>11} {:>11} {:>8} {:>10} {:>10} {:>10} {:>9}",
        "accuracy",
        "parent",
        "lod0 B",
        "lod1 B",
        "total B",
        "saved",
        "dependent",
        "encode ms",
        "decode ms",
        "max err"
    );
    for accuracy in ACCURACIES {
        let mut baseline = 0;
        for parent_residual in [false, true] {
            let report = run(
                &grid,
                TileOptions {
                    accuracy,
                    lod_count: Some(2),
                    parent_residual,
                    ..TileOptions::default()
                },
            )?;
            let total: u64 = report.bytes.iter().sum();
            if !parent_residual {
                baseline = total;
            }
            println!(
                "{:>8} {:>6} {:>11} {:>11} {:>11} {:>7.2}% {:>9.1}% {:>10.1} {:>10.1} {:>9.4}",
                accuracy,
                if parent_residual { "on" } else { "off" },
                report.bytes[0],
                report.bytes[1],
                total,
                100.0 * (1.0 - total as f64 / baseline as f64),
                100.0 * report.dependent as f64 / report.level0_tiles as f64,
                report.encode.as_secs_f64() * 1e3,
                report.decode.as_secs_f64() * 1e3,
                report.max_error
            );
        }
    }
    Ok(())
}
