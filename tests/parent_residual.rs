//! Parent-residual tiles through the public API.

use std::io::Cursor;

use mterrain_rs::{
    DecodedTile, EncodedTile, Error, FileCompress, ParentTile, TileEncoding, TileGeometry,
    TileOptions, TileReader, TileWriter, decode_tile, decode_tile_with_parent,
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

fn options(border: u8, accuracy: f32, parent_residual: bool) -> TileOptions {
    TileOptions {
        stored_side: 64,
        border,
        accuracy,
        lod_count: Some(2),
        parent_residual,
        ..TileOptions::default()
    }
}

/// Build a two-level table; children go through `encode_child_bytes`.
fn build(data: &[u8], options: TileOptions) -> Vec<u8> {
    let geometry = TileGeometry::new(options.stored_side, options.border);
    let mut writer = TileWriter::new(Cursor::new(Vec::new()), SIZE, SIZE, options).unwrap();
    let mut encoder = writer.encoder().unwrap();
    let meta = *writer.metadata();
    let tile = |lod, tx, ty| {
        geometry
            .resample_tile(data, SIZE, SIZE, tx, ty, lod)
            .unwrap()
    };

    let (px_count, py_count) = meta.level_counts(1);
    for py in 0..py_count {
        for px in 0..px_count {
            let encoded = encoder.encode_bytes(&tile(1, px, py)).unwrap();
            let parent = encoder.decode_parent(&encoded).unwrap();
            for (tx, ty) in meta.children(1, px, py) {
                let child = encoder
                    .encode_child_bytes(&tile(0, tx, ty), tx, ty, &parent)
                    .unwrap();
                writer.add_tile_at(0, tx, ty, child).unwrap();
            }
            writer.add_tile_at(1, px, py, encoded).unwrap();
        }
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

/// Every decoded sample is within `accuracy` of its source; returns the number
/// of dependent tiles.
fn check(data: &[u8], table: &[u8], border: u8, accuracy: f32) -> usize {
    let geometry = TileGeometry::new(64, border);
    let mut reader = open(table);
    let meta = *reader.metadata();
    let mut dependent = 0;
    for level in meta.levels() {
        for ty in 0..level.count_y {
            for tx in 0..level.count_x {
                let info = reader.inspect_tile(level.lod, tx, ty).unwrap();
                assert!(level.lod == 0 || !info.parent_dependent);
                dependent += usize::from(info.parent_dependent);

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
    let mut dependent = 0;
    for border in [2u8, 4, 8] {
        for accuracy in [0.02f32, 0.05, 0.5] {
            let table = build(&data, options(border, accuracy, true));
            dependent += check(&data, &table, border, accuracy);
        }
    }
    assert!(dependent > 0, "no tile used the parent");
}

#[test]
fn disabled_knob_matches_independent_encoding() {
    let data = terrain();
    let geometry = TileGeometry::new(64, 2);
    let options = options(2, 0.5, false);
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
    let lossless = build(&data, options(2, 0.0, true));
    assert_eq!(check(&data, &lossless, 2, 0.0), 0);

    let threshold = TileOptions {
        parent_min_savings: usize::MAX,
        ..options(2, 0.5, true)
    };
    assert_eq!(
        blobs(&build(&data, threshold)),
        blobs(&build(&data, options(2, 0.5, false)))
    );
}

#[test]
fn only_dependent_tiles_skip_flatten() {
    let data = terrain();
    let independent = build(&data, options(2, 0.5, false));
    let flattened = open(&independent)
        .level_tiles(0)
        .unwrap()
        .iter()
        .any(|t| t.encoding == TileEncoding::QtqFlatten);
    assert!(flattened, "the terrain should trigger FLATTEN");

    for info in open(&build(&data, options(2, 0.5, true)))
        .level_tiles(0)
        .unwrap()
    {
        if info.parent_dependent {
            assert_eq!(info.encoding, TileEncoding::Qtq);
        }
    }
}

/// The first dependent level-0 tile of `table`.
fn dependent_tile(table: &[u8]) -> (u32, u32) {
    open(table)
        .level_tiles(0)
        .unwrap()
        .iter()
        .find(|t| t.parent_dependent)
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
    let table = build(&data, options(2, 0.5, true));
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
        ..options(2, 0.5, true)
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
fn writer_rejects_misused_dependent_tiles() {
    let data = terrain();
    let geometry = TileGeometry::new(64, 2);
    let tile = |lod, tx, ty| {
        geometry
            .resample_tile(&data, SIZE, SIZE, tx, ty, lod)
            .unwrap()
    };
    let new_writer = |residual| {
        TileWriter::new(
            Cursor::new(Vec::new()),
            SIZE,
            SIZE,
            options(2, 0.5, residual),
        )
        .unwrap()
    };

    let mut writer = new_writer(true);
    let meta = *writer.metadata();
    let mut encoder = writer.encoder().unwrap();
    // A child that uses its parent.
    let (tx, ty, parent, child): (u32, u32, ParentTile, EncodedTile) = {
        let (tx, ty) = dependent_tile(&build(&data, options(2, 0.5, true)));
        let encoded = encoder.encode_bytes(&tile(1, tx / 2, ty / 2)).unwrap();
        let parent = encoder.decode_parent(&encoded).unwrap();
        let child = encoder
            .encode_child_bytes(&tile(0, tx, ty), tx, ty, &parent)
            .unwrap();
        (tx, ty, parent, child)
    };
    assert!(encoder.decode_parent(&child).is_err());
    assert!(
        writer
            .add_tile_at(1, tx / 2, ty / 2, child.clone())
            .is_err()
    );
    assert!(writer.add_tile_at(0, tx ^ 1, ty, child.clone()).is_err());
    assert!(
        new_writer(false)
            .add_tile_at(0, tx, ty, child.clone())
            .is_err()
    );
    drop(parent);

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
