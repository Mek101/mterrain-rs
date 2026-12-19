//! Tiled heightmap storage: per-tile records and whole-map encode/decode.
//!
//! Layout (see `plans/mterrain-rs-format-plan.md`, Part 2):
//! - blob 0: 48-byte metadata (`Metadata`).
//! - blobs 1..N: one tile record each, row-major. A tile record is a 14-byte
//!   clear header followed by the optionally Zstd-compressed body.

use std::ops::Range;

use crate::compress;
use crate::flatten;
use crate::format::{
    FileCompress, FLAG_COMPRESSION_QTQ, FLAG_COMPRESSION_ZSTD, FLAG_FLATTEN_OLS,
    FLATTEN_MIN_HEIGHT_DIFF, FLATTEN_SECTION_HEADER_SIZE, MAX_QTQ_TILE_SIZE, MIN_TILE_SIZE,
    TILE_HEADER_SIZE,
};
use crate::metadata::{self, Metadata};
use crate::qtq;
use crate::{Error, Result};

const KNOWN_TILE_FLAGS: u16 = FLAG_FLATTEN_OLS | FLAG_COMPRESSION_QTQ | FLAG_COMPRESSION_ZSTD;

/// Options controlling tiled heightmap encoding.
#[derive(Debug, Clone)]
pub struct TileOptions {
    /// Tile width/height in pixels; power of two, >= 16.
    pub tile_size: u32,
    /// Maximum allowed height error for QTQ quantization.
    pub accuracy: f32,
    /// Whether tiles use QTQ quadtree compression (otherwise raw f32).
    pub compress_qtq: bool,
    /// Per-tile file compression (Zstd recommended for independent tiles).
    pub file_compress: FileCompress,
    /// World units per pixel, stored in the metadata.
    pub h_scale: f32,
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            tile_size: 64,
            accuracy: 0.02,
            compress_qtq: true,
            file_compress: FileCompress::Zstd,
            h_scale: 1.0,
        }
    }
}

/// A decoded tile: the full stored grid plus the valid (cropped) extents.
#[derive(Debug, Clone)]
pub struct DecodedTile {
    pub tile_x: u32,
    pub tile_y: u32,
    /// Stored tile width in pixels.
    pub width: u32,
    /// Stored tile height in pixels.
    pub height: u32,
    /// Valid column range within the logical grid.
    pub valid_x: Range<u32>,
    /// Valid row range within the logical grid.
    pub valid_y: Range<u32>,
    pub min_height: f32,
    pub max_height: f32,
    /// Full stored tile as `width * height * 4` little-endian f32 bytes.
    pub pixels: Vec<u8>,
}

/// Encode a logical heightmap into a sequence of blobs: blob 0 is the
/// metadata, blobs 1..N are one tile record each (row-major).
///
/// `data` is `logical_width * logical_height * 4` bytes of little-endian f32.
/// The caller applies the global 2^n+1 edge convention before calling: the
/// logical dimensions are final. Edge tiles are padded with NaN holes.
pub fn encode_tiles(
    data: &[u8],
    logical_width: u32,
    logical_height: u32,
    options: &TileOptions,
) -> Result<Vec<Vec<u8>>> {
    if logical_width == 0 || logical_height == 0 {
        return Err(Error::BadWidth(0));
    }
    let expected = (logical_width as usize)
        .checked_mul(logical_height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("grid byte length overflow".into()))?;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }
    validate_options(options)?;

    let tile = options.tile_size;
    let count_x = logical_width.div_ceil(tile);
    let count_y = logical_height.div_ceil(tile);
    let metadata = Metadata {
        count_x,
        count_y,
        tile_width: tile,
        tile_height: tile,
        grid_width: logical_width,
        grid_height: logical_height,
        h_scale: options.h_scale,
    };

    let mut blobs = Vec::with_capacity(1 + metadata.tile_count());
    blobs.push(metadata::write_metadata(&metadata)?);
    for ty in 0..count_y {
        for tx in 0..count_x {
            blobs.push(encode_tile_record(
                data,
                logical_width,
                logical_height,
                tx,
                ty,
                options,
            )?);
        }
    }
    Ok(blobs)
}

/// Decode a whole tape: blob 0 is metadata, blobs 1..N are tiles (row-major).
pub fn decode_tiles(blobs: &[Vec<u8>]) -> Result<Vec<DecodedTile>> {
    let first = blobs
        .first()
        .ok_or_else(|| Error::BadMetadata("empty tape".into()))?;
    let metadata = metadata::read_metadata(first)?;
    let expected = 1 + metadata.tile_count();
    if blobs.len() != expected {
        return Err(Error::BadMetadata(format!(
            "expected {expected} blobs, got {}",
            blobs.len()
        )));
    }
    let mut out = Vec::with_capacity(metadata.tile_count());
    for ty in 0..metadata.count_y {
        for tx in 0..metadata.count_x {
            let idx = metadata.blob_index(tx, ty);
            out.push(decode_tile(&blobs[idx], &metadata, tx, ty)?);
        }
    }
    Ok(out)
}

/// Decode one tile record using the shared metadata and its coordinates.
pub fn decode_tile(
    record: &[u8],
    metadata: &Metadata,
    tile_x: u32,
    tile_y: u32,
) -> Result<DecodedTile> {
    if tile_x >= metadata.count_x || tile_y >= metadata.count_y {
        return Err(Error::BadMetadata(format!(
            "tile coords ({tile_x}, {tile_y}) out of range"
        )));
    }
    if record.len() < TILE_HEADER_SIZE {
        return Err(Error::TooShort {
            needed: TILE_HEADER_SIZE,
            got: record.len(),
        });
    }

    let flags = u16::from_le_bytes([record[0], record[1]]);
    let data_size_before =
        u32::from_le_bytes([record[2], record[3], record[4], record[5]]) as usize;
    let min_height = f32::from_le_bytes([record[6], record[7], record[8], record[9]]);
    let max_height = f32::from_le_bytes([record[10], record[11], record[12], record[13]]);
    validate_tile_flags(flags)?;

    let body = &record[TILE_HEADER_SIZE..];
    let body = if flags & FLAG_COMPRESSION_ZSTD != 0 {
        let decoded = compress::decompress(body, FileCompress::Zstd)?;
        if decoded.len() != data_size_before {
            return Err(Error::BadDataLength {
                expected: data_size_before,
                got: decoded.len(),
            });
        }
        decoded
    } else {
        if body.len() != data_size_before {
            return Err(Error::BadDataLength {
                expected: data_size_before,
                got: body.len(),
            });
        }
        body.to_vec()
    };

    let width = metadata.tile_width;
    let height = metadata.tile_height;
    let pixels = if flags & FLAG_COMPRESSION_QTQ != 0 {
        decode_qtq_body(&body, width, flags)?
    } else {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::BadMetadata("tile byte length overflow".into()))?;
        if body.len() != expected {
            return Err(Error::BadDataLength {
                expected,
                got: body.len(),
            });
        }
        body
    };

    let x0 = tile_x * width;
    let y0 = tile_y * height;
    let valid_x = x0..(x0 + width).min(metadata.grid_width);
    let valid_y = y0..(y0 + height).min(metadata.grid_height);

    Ok(DecodedTile {
        tile_x,
        tile_y,
        width,
        height,
        valid_x,
        valid_y,
        min_height,
        max_height,
        pixels,
    })
}

fn validate_options(options: &TileOptions) -> Result<()> {
    let tile = options.tile_size;
    if tile < MIN_TILE_SIZE || !tile.is_power_of_two() {
        return Err(Error::BadMetadata(format!(
            "tile size {tile} must be a power of two >= {MIN_TILE_SIZE}"
        )));
    }
    if options.compress_qtq {
        if tile > MAX_QTQ_TILE_SIZE {
            return Err(Error::BadMetadata(format!(
                "QTQ tile size {tile} exceeds {MAX_QTQ_TILE_SIZE}"
            )));
        }
    } else {
        let bytes = (tile as u64).pow(2).saturating_mul(4);
        if bytes > u32::MAX as u64 {
            return Err(Error::BadMetadata(format!(
                "raw tile size {tile} produces a body larger than u32"
            )));
        }
    }
    if !(options.accuracy.is_finite() && options.accuracy >= 0.0) {
        return Err(Error::BadMetadata("accuracy must be finite and >= 0".into()));
    }
    if !(options.h_scale.is_finite() && options.h_scale > 0.0) {
        return Err(Error::BadMetadata("h_scale must be finite and > 0".into()));
    }
    Ok(())
}

fn validate_tile_flags(flags: u16) -> Result<()> {
    let unknown = flags & !KNOWN_TILE_FLAGS;
    if unknown != 0 {
        return Err(Error::BadFlags(format!("unknown tile flags {unknown:#06x}")));
    }
    if flags & FLAG_FLATTEN_OLS != 0 && flags & FLAG_COMPRESSION_QTQ == 0 {
        return Err(Error::BadFlags("FLATTEN requires QTQ".into()));
    }
    Ok(())
}

fn encode_tile_record(
    data: &[u8],
    logical_width: u32,
    logical_height: u32,
    tx: u32,
    ty: u32,
    options: &TileOptions,
) -> Result<Vec<u8>> {
    let tile = options.tile_size;
    let x0 = tx * tile;
    let y0 = ty * tile;
    let x_end = ((tx + 1) * tile).min(logical_width);
    let y_end = ((ty + 1) * tile).min(logical_height);

    let pixel_count = (tile as usize)
        .checked_mul(tile as usize)
        .ok_or_else(|| Error::BadMetadata("tile pixel count overflow".into()))?;
    let mut floats = vec![f32::NAN; pixel_count];

    for y in y0..y_end {
        for x in x0..x_end {
            let src = ((y * logical_width + x) as usize) * 4;
            let v = f32::from_le_bytes([data[src], data[src + 1], data[src + 2], data[src + 3]]);
            floats[((y - y0) * tile + (x - x0)) as usize] = v;
        }
    }

    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in &floats {
        if v.is_nan() {
            continue;
        }
        min = min.min(v);
        max = max.max(v);
    }
    if min > max {
        min = f32::NAN;
        max = f32::NAN;
    }

    let mut flags = 0u16;
    let mut body = Vec::new();

    if options.compress_qtq {
        let mut working = floats.clone();
        if max - min > FLATTEN_MIN_HEIGHT_DIFF {
            let devision = flatten::devision_for_width(tile)?;
            let header = flatten::flatten_ols(&mut working, tile, devision)?;
            flags |= FLAG_FLATTEN_OLS;
            body.extend_from_slice(&header);
        }
        flags |= FLAG_COMPRESSION_QTQ;
        body.extend_from_slice(&qtq::compress_qtq(&working, tile, options.accuracy)?);
    } else {
        for v in &floats {
            body.extend_from_slice(&v.to_le_bytes());
        }
    }

    let data_size_before = u32::try_from(body.len())
        .map_err(|_| Error::BadMetadata("tile body larger than u32".into()))?;
    if options.file_compress == FileCompress::Zstd {
        body = compress::compress(&body, FileCompress::Zstd)?;
        flags |= FLAG_COMPRESSION_ZSTD;
    }

    let mut record = Vec::with_capacity(TILE_HEADER_SIZE + body.len());
    record.extend_from_slice(&flags.to_le_bytes());
    record.extend_from_slice(&data_size_before.to_le_bytes());
    record.extend_from_slice(&min.to_le_bytes());
    record.extend_from_slice(&max.to_le_bytes());
    record.extend_from_slice(&body);
    Ok(record)
}

fn decode_qtq_body(body: &[u8], width: u32, flags: u16) -> Result<Vec<u8>> {
    if width > MAX_QTQ_TILE_SIZE {
        return Err(Error::BadMetadata(format!(
            "QTQ tile width {width} exceeds {MAX_QTQ_TILE_SIZE}"
        )));
    }
    let mut floats = if flags & FLAG_FLATTEN_OLS != 0 {
        if body.is_empty() {
            return Err(Error::BadFlatten("empty FLATTEN data".into()));
        }
        let devision_log2 = body[0];
        if devision_log2 == 0 || devision_log2 > 15 {
            return Err(Error::BadFlatten(format!(
                "devision_log2 {devision_log2} out of range"
            )));
        }
        let devision = 1u32 << devision_log2;
        let flatten_size =
            1 + (devision as usize) * (devision as usize) * FLATTEN_SECTION_HEADER_SIZE;
        if body.len() < flatten_size {
            return Err(Error::BadFlatten("FLATTEN header too short".into()));
        }
        let mut floats = qtq::decompress_qtq(&body[flatten_size..], width)?;
        flatten::unflatten_ols(&mut floats, width, &body[..flatten_size])?;
        floats
    } else {
        qtq::decompress_qtq(body, width)?
    };

    let mut out = Vec::with_capacity(floats.len() * 4);
    for v in floats.drain(..) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Write `blobs` (metadata + tiles, row-major) into a blob-tape `.bt` stream.
pub fn write_tape<W: std::io::Write + std::io::Seek>(dst: W, blobs: &[Vec<u8>]) -> Result<W> {
    let count = u32::try_from(blobs.len())
        .map_err(|_| Error::BadMetadata("too many blobs for a tape".into()))?;
    let mut writer = blob_tape::Writer::new(dst, count).map_err(tape_err)?;
    for blob in blobs {
        writer.add_blob(blob).map_err(tape_err)?;
    }
    writer.finish().map_err(tape_err)
}

/// Read every blob from a blob-tape `.bt` stream into memory (checksums
/// verified).
pub fn read_tape<R: std::io::Read + std::io::Seek>(src: R) -> Result<Vec<Vec<u8>>> {
    let mut reader = blob_tape::Reader::open(src).map_err(tape_err)?;
    let mut blobs = Vec::with_capacity(reader.len());
    for i in 0..reader.len() {
        blobs.push(reader.read_blob(i).map_err(tape_err)?);
    }
    Ok(blobs)
}

fn tape_err(e: blob_tape::Error) -> Error {
    Error::Tape(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{read_metadata, write_metadata};

    fn make_grid(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..height {
            for x in 0..width {
                out.extend_from_slice(&((x + y) as f32 * 0.1).to_le_bytes());
            }
        }
        out
    }

    fn local_float(tile: &DecodedTile, lx: u32, ly: u32) -> f32 {
        let idx = ((ly * tile.width + lx) as usize) * 4;
        f32::from_le_bytes([
            tile.pixels[idx],
            tile.pixels[idx + 1],
            tile.pixels[idx + 2],
            tile.pixels[idx + 3],
        ])
    }

    #[test]
    fn metadata_roundtrip() {
        let m = Metadata {
            count_x: 4,
            count_y: 2,
            tile_width: 64,
            tile_height: 64,
            grid_width: 250,
            grid_height: 120,
            h_scale: 2.5,
        };
        let bytes = write_metadata(&m).unwrap();
        assert_eq!(bytes.len(), 48);
        assert_eq!(&bytes[0..4], &[0x4D, 0x54, 0x49, 0x4C]);
        assert_eq!(bytes[4], 0);
        assert_eq!(bytes[34], 0);
        assert_eq!(read_metadata(&bytes).unwrap(), m);
    }

    #[test]
    fn metadata_rejects_bad_counts() {
        let m = Metadata {
            count_x: 5, // 250 / 64 = 3.9 -> ceil is 4
            count_y: 2,
            tile_width: 64,
            tile_height: 64,
            grid_width: 250,
            grid_height: 120,
            h_scale: 1.0,
        };
        assert!(write_metadata(&m).is_err());
    }

    #[test]
    fn raw_roundtrip_exact_with_padding() {
        let (w, h) = (50u32, 30u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let meta = read_metadata(&blobs[0]).unwrap();
        assert_eq!((meta.count_x, meta.count_y), (4, 2));
        let tiles = decode_tiles(&blobs).unwrap();
        assert_eq!(tiles.len(), 8);

        for tile in &tiles {
            let x0 = tile.tile_x * tile.width;
            let y0 = tile.tile_y * tile.height;
            for ly in 0..tile.height {
                for lx in 0..tile.width {
                    let gx = x0 + lx;
                    let gy = y0 + ly;
                    let got = local_float(tile, lx, ly);
                    if gx < w && gy < h {
                        let expected = (gx + gy) as f32 * 0.1;
                        assert_eq!(got, expected);
                    } else {
                        assert!(got.is_nan(), "padding should be NaN");
                    }
                }
            }
        }
    }

    #[test]
    fn qtq_roundtrip_tolerance() {
        let (w, h) = (64u32, 64u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            tile_size: 32,
            compress_qtq: true,
            file_compress: FileCompress::None,
            accuracy: 0.05,
            h_scale: 1.0,
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let tiles = decode_tiles(&blobs).unwrap();
        for tile in &tiles {
            let x0 = tile.tile_x * tile.width;
            let y0 = tile.tile_y * tile.height;
            for ly in 0..tile.height {
                for lx in 0..tile.width {
                    let gx = x0 + lx;
                    let gy = y0 + ly;
                    let got = local_float(tile, lx, ly);
                    let expected = (gx + gy) as f32 * 0.1;
                    assert!(
                        (got - expected).abs() < 0.1,
                        "tile ({},{}) local ({},{}) got {got} expected {expected}",
                        tile.tile_x,
                        tile.tile_y,
                        lx,
                        ly
                    );
                }
            }
        }
    }

    #[test]
    fn zstd_raw_roundtrip_exact() {
        let (w, h) = (32u32, 32u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let tiles = decode_tiles(&blobs).unwrap();
        for tile in &tiles {
            let x0 = tile.tile_x * tile.width;
            let y0 = tile.tile_y * tile.height;
            for ly in 0..tile.height {
                for lx in 0..tile.width {
                    let got = local_float(tile, lx, ly);
                    let expected = (x0 + lx + y0 + ly) as f32 * 0.1;
                    assert_eq!(got, expected);
                }
            }
        }
    }

    #[test]
    fn all_hole_tile() {
        let (w, h) = (16u32, 16u32);
        let data = vec![0u8; (w * h * 4) as usize]; // 0.0 encoded bytes
        // Replace with NaN bytes.
        let nan = f32::NAN.to_le_bytes();
        let data: Vec<u8> = data
            .chunks_exact(4)
            .flat_map(|_| nan.iter().copied())
            .collect();
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: true,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let tiles = decode_tiles(&blobs).unwrap();
        assert_eq!(tiles.len(), 1);
        assert!(tiles[0].min_height.is_nan());
        assert!(tiles[0].max_height.is_nan());
        for ly in 0..16 {
            for lx in 0..16 {
                assert!(local_float(&tiles[0], lx, ly).is_nan());
            }
        }
    }

    #[test]
    fn unknown_tile_flag_rejected() {
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            tile_width: 16,
            tile_height: 16,
            grid_width: 16,
            grid_height: 16,
            h_scale: 1.0,
        };
        let record = {
            let mut r = Vec::new();
            r.extend_from_slice(&0x8000u16.to_le_bytes()); // unknown flag
            r.extend_from_slice(&0u32.to_le_bytes()); // data_size_before
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r
        };
        assert!(decode_tile(&record, &m, 0, 0).is_err());
    }

    #[test]
    fn flatten_requires_qtq() {
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            tile_width: 16,
            tile_height: 16,
            grid_width: 16,
            grid_height: 16,
            h_scale: 1.0,
        };
        let record = {
            let mut r = Vec::new();
            r.extend_from_slice(&FLAG_FLATTEN_OLS.to_le_bytes()); // FLATTEN without QTQ
            r.extend_from_slice(&0u32.to_le_bytes());
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r
        };
        assert!(decode_tile(&record, &m, 0, 0).is_err());
    }

    #[test]
    fn tape_roundtrip() {
        use std::io::{Cursor, Seek};

        let (w, h) = (40u32, 24u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let mut file = write_tape(Cursor::new(Vec::new()), &blobs).unwrap();
        file.set_position(0);
        let read = read_tape(file).unwrap();
        assert_eq!(read, blobs);

        let tiles = decode_tiles(&read).unwrap();
        assert_eq!(tiles.len(), 6); // ceil(40/16)=3 x ceil(24/16)=2
    }
}
