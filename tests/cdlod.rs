//! End-to-end check of the CDLOD quadtree layout through the public API:
//! write every level of a map with `TileGeometry`, read it back and check the
//! level shapes and the node bounds against the decoded samples.

use std::io::Cursor;

use mterrain_rs::{FileCompress, TileGeometry, TileOptions, TileReader, TileWriter};

fn terrain(w: u32, h: u32) -> Vec<f32> {
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (fx, fy) = (x as f32, y as f32);
            let hole = (400..460).contains(&x) && (300..340).contains(&y);
            if hole {
                f32::NAN
            } else {
                120.0 * (fx * 0.013).sin() * (fy * 0.017).cos()
                    + 15.0 * (fx * 0.11 + fy * 0.07).sin()
            }
        })
        .collect()
}

#[test]
fn quadtree_levels_and_bounds() {
    let (w, h) = (1000u32, 700u32);
    let data = terrain(w, h);
    let opts = TileOptions {
        stored_side: 64,
        border: 4,
        accuracy: 0.05,
        compress_qtq: true,
        file_compress: FileCompress::Zstd(3),
        horizontal_scale: 0.5,
        ..Default::default()
    };
    let mut writer = TileWriter::new(Cursor::new(Vec::new()), w, h, opts).unwrap();
    let meta = *writer.metadata();
    let geom = TileGeometry::from_metadata(&meta);
    for level in meta.levels() {
        for ty in 0..level.count_y {
            for tx in 0..level.count_x {
                let tile = geom
                    .resample_tile_from(|x, y| data[y * w as usize + x], w, h, tx, ty, level.lod)
                    .unwrap();
                let tile = writer.encoder().unwrap().encode_bytes(&tile).unwrap();
                writer.add_tile_at(level.lod, tx, ty, tile).unwrap();
            }
        }
    }
    let table = writer.finish().unwrap().into_inner();

    let reader = TileReader::open(Cursor::new(table), true).unwrap();
    let meta = *reader.metadata();
    let shapes: Vec<_> = meta.levels().map(|l| (l.count_x, l.count_y)).collect();
    assert_eq!(shapes, [(17, 12), (9, 6), (5, 3), (3, 2), (2, 1), (1, 1)]);
    for level in meta.levels() {
        assert_eq!(level.stored_side, 64);
        assert_eq!(level.logical, 60);
        assert_eq!(level.sample_spacing(&meta), 0.5 * (1 << level.lod) as f32);
    }

    let (left, logical, half) = (2usize, 60usize, 30usize);
    for level in meta.levels() {
        for ty in 0..level.count_y {
            for tx in 0..level.count_x {
                let (lo, hi) = reader.bounds().get(level.lod, tx, ty).unwrap();
                assert!(lo <= hi, "lod {} ({tx},{ty}) has no data", level.lod);
                let inside = |v: f32| v.is_nan() || (lo <= v && v <= hi);

                let tile = reader.read_tile_at(level.lod, tx, ty).unwrap().to_f32_vec();
                for y in left..=left + logical {
                    for &v in &tile[y * 64 + left..=y * 64 + left + logical] {
                        assert!(inside(v), "lod {} ({tx},{ty}): {v}", level.lod);
                    }
                }

                if let Some((px, py)) = meta.parent(level.lod, tx, ty) {
                    let parent = reader
                        .read_tile_at(level.lod + 1, px, py)
                        .unwrap()
                        .to_f32_vec();
                    let ox = left + (tx as usize & 1) * half;
                    let oy = left + (ty as usize & 1) * half;
                    for y in oy..=oy + half {
                        for &v in &parent[y * 64 + ox..=y * 64 + ox + half] {
                            assert!(inside(v), "lod {} ({tx},{ty}) morph target", level.lod);
                        }
                    }
                }

                for (cx, cy) in meta.children(level.lod, tx, ty) {
                    let (clo, chi) = reader.bounds().get(level.lod - 1, cx, cy).unwrap();
                    assert!(lo <= clo && chi <= hi);
                }
            }
        }
    }
}
