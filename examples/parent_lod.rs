//! Measure what parent-residual tiles save over a full LOD pyramid, for
//! several chain lengths ([`TileOptions::parent_depth`]).
//!
//! ```text
//! cargo run --release --example parent_lod -- [grid.f32 width height]
//! ```
//!
//! `grid.f32` holds `width * height` little-endian f32 heights (NaN = hole).
//! Without arguments a synthetic terrain is used, which only shows that the
//! pipeline works: decide with real data.

use std::collections::HashMap;
use std::io::Cursor;
use std::time::{Duration, Instant};

use mterrain_rs::{ParentTile, TileGeometry, TileOptions, TileReader, TileWriter};

const ACCURACIES: [f32; 7] = [0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0];

/// `parent_depth` values to compare; 0 is the baseline.
const DEPTHS: [u8; 5] = [0, 1, 2, 3, u8::MAX];

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

struct Grid {
    data: Vec<u8>,
    width: u32,
    height: u32,
}

struct Report {
    /// Stored record bytes per level.
    bytes: Vec<u64>,
    dependent: usize,
    /// Tiles below the top level.
    with_parent: usize,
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
    // Coarsest first, keeping only the level above the one being encoded.
    let mut parents: HashMap<(u32, u32), ParentTile> = HashMap::new();
    for lod in (0..meta.lod_count).rev() {
        let (count_x, count_y) = meta.level_counts(lod);
        let mut decoded = HashMap::new();

        for ty in 0..count_y {
            for tx in 0..count_x {
                let samples = tile(lod, tx, ty)?;
                let start = Instant::now();
                let encoded = match parents.get(&(tx / 2, ty / 2)) {
                    Some(parent) => encoder.encode_child_bytes(&samples, lod, tx, ty, parent)?,
                    None => encoder.encode_bytes(&samples)?,
                };
                if lod > 0 {
                    decoded.insert((tx, ty), encoder.decode_parent(&encoded)?);
                }
                encode += start.elapsed();
                writer.add_tile_at(lod, tx, ty, encoded)?;
            }
        }

        parents = decoded;
    }

    let table = writer.finish()?.into_inner();
    let mut reader = TileReader::open(Cursor::new(table), true)?;
    let mut report = Report {
        bytes: vec![0; usize::from(meta.lod_count)],
        dependent: 0,
        with_parent: 0,
        encode,
        decode: Duration::ZERO,
        max_error: 0.0,
    };

    for lod in 0..meta.lod_count {
        for info in reader.level_tiles(lod)? {
            report.bytes[usize::from(lod)] += info.stored_bytes;
            report.dependent += usize::from(info.parent_dependency.is_some());
            report.with_parent += usize::from(lod + 1 < meta.lod_count);

            // A cold read: a dependent tile reads and decodes its ancestors too.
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
    println!("{}x{} samples, full pyramid", grid.width, grid.height);
    println!(
        "{:>8} {:>5} {:>11} {:>8} {:>10} {:>10} {:>10} {:>9}  bytes per level, 0 first",
        "accuracy", "depth", "total B", "saved", "dependent", "encode ms", "decode ms", "max err"
    );

    for accuracy in ACCURACIES {
        let mut baseline = 0;
        for parent_depth in DEPTHS {
            let report = run(
                &grid,
                TileOptions {
                    accuracy,
                    parent_depth,
                    ..TileOptions::default()
                },
            )?;

            let total: u64 = report.bytes.iter().sum();
            if parent_depth == 0 {
                baseline = total;
            }

            let depth = match parent_depth {
                u8::MAX => "max".to_string(),
                d => d.to_string(),
            };

            let levels: Vec<String> = report.bytes.iter().map(u64::to_string).collect();

            println!(
                "{:>8} {:>5} {:>11} {:>7.2}% {:>9.1}% {:>10.1} {:>10.1} {:>9.4}  {}",
                accuracy,
                depth,
                total,
                100.0 * (1.0 - total as f64 / baseline as f64),
                100.0 * report.dependent as f64 / report.with_parent as f64,
                report.encode.as_secs_f64() * 1e3,
                report.decode.as_secs_f64() * 1e3,
                report.max_error,
                levels.join(" ")
            );
        }
    }
    Ok(())
}
