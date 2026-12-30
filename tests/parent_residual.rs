//! Parent-residual tiles through the public API.

use std::collections::HashMap;
use std::io::Cursor;

use mterrain_rs::{
    DecodedTile, Error, FileCompress, ParentTile, TileEncoding, TileGeometry, TileOptions,
    TileReader, TileWriter, decode_tile, decode_tile_with_parent,
};

const SIZE: u32 = 225;

/// Curved terrain, steep enough for FLATTEN, with a hole.
fn terrain() -> Vec<u8> {
    (0..SIZE)
        .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
        .map(|(x, y)| {
            if (60..75).contains(&x) && (40..52).contains(&y) {
                return f32::NAN;
            }
            let (x, y) = (x as f32, y as f32);
            60.0 * (x / 17.0).sin() * (y / 23.0).cos() + 0.7 * x + 0.02 * (x * 1.7 + y * 2.3).sin()
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

fn options(border: u8, accuracy: f32, parent_depth: u8) -> TileOptions {
    TileOptions {
        stored_side: 32,
        border,
        accuracy,
        parent_depth,
        ..TileOptions::default()
    }
}

/// Build a full pyramid, coarsest level first; tiles with a parent go through
/// `encode_child_bytes`.
fn build(data: &[u8], options: TileOptions) -> Vec<u8> {
    let geometry = TileGeometry::new(options.stored_side, options.border);
    let mut writer = TileWriter::new(Cursor::new(Vec::new()), SIZE, SIZE, options).unwrap();
    let mut encoder = writer.encoder().unwrap();
    let meta = *writer.metadata();
    assert!(meta.lod_count >= 4);

    let mut parents: HashMap<(u32, u32), ParentTile> = HashMap::new();
    for lod in (0..meta.lod_count).rev() {
        let level = meta.level(lod).unwrap();
        let mut decoded = HashMap::new();
        for ty in 0..level.count_y {
            for tx in 0..level.count_x {
                let tile = geometry
                    .resample_tile(data, SIZE, SIZE, tx, ty, lod)
                    .unwrap();
                let encoded = match parents.get(&(tx / 2, ty / 2)) {
                    Some(parent) => encoder.encode_child_bytes(&tile, lod, tx, ty, parent),
                    None => encoder.encode_bytes(&tile),
                }
                .unwrap();
                if lod > 0 {
                    decoded.insert((tx, ty), encoder.decode_parent(&encoded).unwrap());
                }
                writer.add_tile_at(lod, tx, ty, encoded).unwrap();
            }
        }
        parents = decoded;
    }
    writer.finish().unwrap().into_inner()
}

fn open(table: &[u8]) -> TileReader<Cursor<&[u8]>> {
    TileReader::open(Cursor::new(table), true).unwrap()
}

/// Every blob of a table, which does not depend on the order of writing.
fn blobs(table: &[u8]) -> Vec<Vec<u8>> {
    let mut reader = blob_table::Reader::open(Cursor::new(table)).unwrap();
    (0..reader.len())
        .map(|i| reader.read_blob(i, true).unwrap())
        .collect()
}

/// Every decoded sample is within `accuracy` of its source, and no chain of
/// dependent tiles is longer than `depth`. Returns the number of dependent
/// tiles of each level.
fn check(data: &[u8], table: &[u8], border: u8, accuracy: f32, depth: u8) -> Vec<usize> {
    let geometry = TileGeometry::new(32, border);
    let mut reader = open(table);
    let meta = *reader.metadata();
    let mut dependent = Vec::new();
    for level in meta.levels() {
        dependent.push(0);
        for ty in 0..level.count_y {
            for tx in 0..level.count_x {
                let (mut lod, mut x, mut y, mut chain) = (level.lod, tx, ty, 0u32);
                while let Some(parent) = reader.inspect_tile(lod, x, y).unwrap().parent_dependency {
                    assert_eq!(meta.parent(lod, x, y), Some(parent));
                    (x, y) = parent;
                    lod += 1;
                    chain += 1;
                }
                assert!(
                    chain <= u32::from(depth),
                    "chain of {chain} at {}",
                    level.lod
                );
                dependent[usize::from(level.lod)] += usize::from(chain > 0);

                let source = geometry
                    .resample_tile(data, SIZE, SIZE, tx, ty, level.lod)
                    .unwrap();
                let decoded = reader.read_tile(level.lod, tx, ty).unwrap();
                for (a, b) in source.as_chunks::<4>().0.iter().zip(decoded.to_f32_vec()) {
                    let a = f32::from_le_bytes(*a);
                    assert_eq!(a.is_nan(), b.is_nan(), "hole in ({tx}, {ty})");
                    assert!(
                        a.is_nan() || (a - b).abs() <= accuracy + 1e-4,
                        "lod {} tile ({tx}, {ty}): {a} vs {b}",
                        level.lod
                    );
                }
            }
        }
    }
    dependent
}

#[test]
fn roundtrip_stays_within_accuracy() {
    let data = terrain();
    for depth in [1u8, 2, u8::MAX] {
        let mut total: Vec<usize> = Vec::new();
        for border in [2u8, 8] {
            for accuracy in [0.02f32, 0.05, 0.5] {
                let table = build(&data, options(border, accuracy, depth));
                let dependent = check(&data, &table, border, accuracy, depth);
                total.resize(total.len().max(dependent.len()), 0);
                for (sum, n) in total.iter_mut().zip(&dependent) {
                    *sum += n;
                }
            }
        }
        assert!(total[0] > 0, "depth {depth}: level 0 never used its parent");
        for (lod, n) in total.iter().enumerate() {
            if lod % (usize::from(depth) + 1) == usize::from(depth) {
                assert_eq!(*n, 0, "depth {depth}: level {lod} must be independent");
            }
        }
        if depth > 1 {
            assert!(total[1] > 0, "depth {depth}: level 1 never used its parent");
        }
    }
}

#[test]
fn zero_depth_matches_independent_encoding() {
    let data = terrain();
    let geometry = TileGeometry::new(32, 2);
    let options = options(2, 0.5, 0);
    let mut writer = TileWriter::new(Cursor::new(Vec::new()), SIZE, SIZE, options.clone()).unwrap();
    let mut encoder = writer.encoder().unwrap();
    for level in writer.metadata().levels() {
        for ty in 0..level.count_y {
            for tx in 0..level.count_x {
                let tile = geometry
                    .resample_tile(&data, SIZE, SIZE, tx, ty, level.lod)
                    .unwrap();
                let encoded = encoder.encode_bytes(&tile).unwrap();
                writer.add_tile_at(level.lod, tx, ty, encoded).unwrap();
            }
        }
    }
    let independent = writer.finish().unwrap().into_inner();
    assert_eq!(blobs(&build(&data, options)), blobs(&independent));
}

#[test]
fn lossless_and_unreachable_threshold_stay_independent() {
    let data = terrain();
    let lossless = build(&data, options(2, 0.0, u8::MAX));
    let dependent = check(&data, &lossless, 2, 0.0, 0);
    assert!(dependent.iter().all(|&n| n == 0));

    let threshold = TileOptions {
        parent_min_savings: usize::MAX,
        ..options(2, 0.5, u8::MAX)
    };
    // Only the metadata blob records that dependencies were allowed.
    assert_eq!(
        blobs(&build(&data, threshold))[1..],
        blobs(&build(&data, options(2, 0.5, 0)))[1..]
    );
}

#[test]
fn only_dependent_tiles_skip_flatten() {
    let data = terrain();
    let independent = build(&data, options(2, 0.5, 0));
    let flattened = open(&independent)
        .level_tiles(0)
        .unwrap()
        .iter()
        .any(|t| t.encoding == TileEncoding::QtqFlatten);
    assert!(flattened, "the terrain should trigger FLATTEN");

    let table = build(&data, options(2, 0.5, u8::MAX));
    let mut reader = open(&table);
    for lod in 0..reader.metadata().lod_count {
        for info in reader.level_tiles(lod).unwrap() {
            if info.parent_dependency.is_some() {
                assert_eq!(info.encoding, TileEncoding::Qtq);
            }
        }
    }
}

/// A consumer with a tile cache: every level is decoded from the parents it
/// already holds, through both reader styles.
#[test]
fn metadata_tells_which_levels_may_depend() {
    let data = terrain();

    for depth in [0u8, 1, 2, u8::MAX] {
        let table = build(&data, options(2, 0.5, depth));
        let mut reader = open(&table);
        let meta = *reader.metadata();
        assert_eq!(meta.parent_depth, depth);

        for lod in 0..meta.lod_count {
            let below_top = lod + 1 < meta.lod_count;
            let expected = below_top && u16::from(lod) % (u16::from(depth) + 1) != u16::from(depth);
            assert_eq!(
                meta.may_depend_on_parent(lod),
                expected,
                "depth {depth} lod {lod}"
            );

            // Passing the parent without checking the tile always works.
            for info in reader.level_tiles(lod).unwrap() {
                assert!(expected || info.parent_dependency.is_none());
                if let Some((px, py)) = meta.parent(lod, info.tile_x, info.tile_y) {
                    let parent = reader.read_tile(lod + 1, px, py).unwrap();
                    let with = reader
                        .read_tile_with_parent(lod, info.tile_x, info.tile_y, &parent)
                        .unwrap();
                    let without = reader.read_tile(lod, info.tile_x, info.tile_y).unwrap();
                    assert_eq!(with.pixels, without.pixels);
                }
            }
        }
    }

    let lossless = build(&data, options(2, 0.0, u8::MAX));
    assert_eq!(open(&lossless).metadata().parent_depth, 0);
}

#[test]
fn decoding_from_a_tile_cache() {
    let data = terrain();
    let table = build(&data, options(2, 0.5, u8::MAX));
    let mut reader = open(&table);
    let meta = *reader.metadata();

    let mut cache: HashMap<(u8, u32, u32), DecodedTile> = HashMap::new();
    let mut dependent = 0;
    for lod in (0..meta.lod_count).rev() {
        for info in reader.level_tiles(lod).unwrap() {
            let (tx, ty) = (info.tile_x, info.tile_y);

            let tile = match info.parent_dependency {
                Some((px, py)) => {
                    dependent += 1;
                    let parent = &cache[&(lod + 1, px, py)];
                    let tile = reader.read_tile_with_parent(lod, tx, ty, parent).unwrap();
                    let at = reader
                        .read_tile_with_parent_at(lod, tx, ty, parent)
                        .unwrap();
                    assert_eq!(at.pixels, tile.pixels);
                    tile
                }
                None => reader.read_tile(lod, tx, ty).unwrap(),
            };
            assert_eq!(tile.pixels, reader.read_tile(lod, tx, ty).unwrap().pixels);
            cache.insert((lod, tx, ty), tile);
        }
    }
    assert!(dependent > 0);

    // A tile that is not the parent is rejected; an independent tile ignores it.
    let (tx, ty) = dependent_tile(&table);
    let wrong = &cache[&(1, 1 - tx / 2, ty / 2)];
    assert!(reader.read_tile_with_parent(0, tx, ty, wrong).is_err());

    let top = meta.lod_count - 1;
    assert!(reader.read_tile_with_parent(top, 0, 0, wrong).is_ok());
}

/// The first dependent level-0 tile of `table`.
fn dependent_tile(table: &[u8]) -> (u32, u32) {
    open(table)
        .level_tiles(0)
        .unwrap()
        .iter()
        .find(|t| t.parent_dependency.is_some())
        .map(|t| (t.tile_x, t.tile_y))
        .expect("a dependent tile")
}

/// The record bytes of tile `(tx, ty)` of level 0, read through blob-table.
fn record(table: &[u8], tx: u32, ty: u32) -> Vec<u8> {
    let index = open(table).metadata().blob_index(0, tx, ty).unwrap();
    let mut reader = blob_table::Reader::open(Cursor::new(table)).unwrap();
    reader.read_blob(index, true).unwrap()
}

#[test]
fn decoding_checks_the_parent() {
    let data = terrain();
    let table = build(&data, options(2, 0.5, u8::MAX));
    let (tx, ty) = dependent_tile(&table);
    let mut reader = open(&table);
    let meta = *reader.metadata();
    let bytes = record(&table, tx, ty);
    let parent = reader.read_tile(1, tx / 2, ty / 2).unwrap();

    let decoded = decode_tile_with_parent(&bytes, &meta, 0, tx, ty, &parent).unwrap();
    assert_eq!(decoded.pixels, reader.read_tile(0, tx, ty).unwrap().pixels);
    assert!(decode_tile(&bytes, &meta, 0, tx, ty).is_err());

    let other: DecodedTile = reader.read_tile(1, 1 - tx / 2, ty / 2).unwrap();
    assert!(decode_tile_with_parent(&bytes, &meta, 0, tx, ty, &other).is_err());
}

#[test]
fn corrupt_records_are_rejected_without_panicking() {
    let data = terrain();
    let raw = TileOptions {
        file_compress: FileCompress::None,
        ..options(2, 0.5, u8::MAX)
    };
    let table = build(&data, raw);
    let (tx, ty) = dependent_tile(&table);
    let mut reader = open(&table);
    let meta = *reader.metadata();
    let bytes = record(&table, tx, ty);
    let parent = reader.read_tile(1, tx / 2, ty / 2).unwrap();

    // Every truncation, with the header's body size kept consistent.
    for len in 14..bytes.len() {
        let mut cut = bytes[..len].to_vec();
        cut[2..6].copy_from_slice(&((len - 14) as u32).to_le_bytes());
        assert!(decode_tile_with_parent(&cut, &meta, 0, tx, ty, &parent).is_err());
    }
    // Arbitrary corruption may decode, but must not panic.
    for i in 14..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 0x5A;
        let _ = decode_tile_with_parent(&bad, &meta, 0, tx, ty, &parent);
    }
    // Without the flag, Parent leaves have no prediction.
    let mut unflagged = bytes.clone();
    unflagged[1] &= !1;
    assert!(decode_tile(&unflagged, &meta, 0, tx, ty).is_err());
}

#[test]
fn a_dependent_tile_can_be_a_parent() {
    let data = terrain();
    let table = build(&data, options(2, 0.5, u8::MAX));
    let mut reader = open(&table);
    let meta = *reader.metadata();
    // A tile above level 0 that depends on its own parent.
    let (tx, ty) = reader
        .level_tiles(1)
        .unwrap()
        .iter()
        .find(|t| t.parent_dependency.is_some())
        .map(|t| (t.tile_x, t.tile_y))
        .expect("a dependent level-1 tile");
    let index = meta.blob_index(1, tx, ty).unwrap();
    let bytes = blobs(&table).swap_remove(index);
    let parent = reader.read_tile(2, tx / 2, ty / 2).unwrap();
    let decoded = decode_tile_with_parent(&bytes, &meta, 1, tx, ty, &parent).unwrap();
    assert_eq!(decoded.pixels, reader.read_tile(1, tx, ty).unwrap().pixels);
}

#[test]
fn writer_rejects_misused_dependent_tiles() {
    let data = terrain();
    let geometry = TileGeometry::new(32, 2);
    let tile = |lod, tx, ty| {
        geometry
            .resample_tile(&data, SIZE, SIZE, tx, ty, lod)
            .unwrap()
    };
    let new_writer = |depth| {
        TileWriter::new(Cursor::new(Vec::new()), SIZE, SIZE, options(2, 0.5, depth)).unwrap()
    };

    let mut writer = new_writer(1);
    let meta = *writer.metadata();
    let mut encoder = writer.encoder().unwrap();
    // A child that uses its parent.
    let (tx, ty) = dependent_tile(&build(&data, options(2, 0.5, 1)));
    let encoded = encoder.encode_bytes(&tile(1, tx / 2, ty / 2)).unwrap();
    let parent = encoder.decode_parent(&encoded).unwrap();
    let child = encoder
        .encode_child_bytes(&tile(0, tx, ty), 0, tx, ty, &parent)
        .unwrap();
    assert!(
        writer
            .add_tile_at(1, tx / 2, ty / 2, child.clone())
            .is_err()
    );
    assert!(writer.add_tile_at(0, tx ^ 1, ty, child.clone()).is_err());
    assert!(new_writer(0).add_tile_at(0, tx, ty, child.clone()).is_err());

    // Store a different parent than the one the child was encoded against.
    writer.add_tile_at(0, tx, ty, child).unwrap();
    for level in meta.levels() {
        for y in 0..level.count_y {
            for x in 0..level.count_x {
                if (level.lod, x, y) != (0, tx, ty) {
                    writer.add_null_tile_at(level.lod, x, y).unwrap();
                }
            }
        }
    }
    assert!(matches!(writer.finish(), Err(Error::WriterState(_))));
}
