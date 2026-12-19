//! Tiled heightmap storage: per-tile records and whole-map encode/decode.
//!
//! Layout (see `plans/mterrain-rs-format-plan.md`, Part 2):
//! - blob 0: 48-byte metadata (`Metadata`).
//! - blobs 1..N: one tile record each, row-major. A tile record is a 14-byte
//!   clear header followed by the optionally Zstd-compressed body.

use std::io::{Read, Seek};
use std::ops::Range;

use blob_tape::ReadAt;

use crate::compress;
use crate::flatten;
use crate::format::{
    FLAG_COMPRESSION_QTQ, FLAG_COMPRESSION_ZSTD, FLAG_FLATTEN_OLS, FLATTEN_MIN_HEIGHT_DIFF,
    FLATTEN_SECTION_HEADER_SIZE, FLATTEN_SECTION_WIDTH, FileCompress, MAX_TILE_SIZE,
    MIN_BLOCK_SIZE, MIN_TILE_SIZE, QTQ_HEADER_SIZE, TILE_HEADER_SIZE,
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

/// A fully assembled logical heightmap, with tile padding cropped away.
#[derive(Debug, Clone)]
pub struct DecodedMap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    pub metadata: Metadata,
}

/// A blob-tape reader that fetches only the requested tile payloads.
#[derive(Debug)]
pub struct TileReader<R> {
    reader: blob_tape::Reader<R>,
    metadata: Metadata,
    /// Whether `read_tile` / `read_tile_at` verify each tile payload's
    /// blob-tape CRC32C. Metadata (blob 0) is always verified.
    verify: bool,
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
    metadata::validate(&metadata)?;
    let tile_count = metadata.tile_count();

    let mut blobs = Vec::with_capacity(1 + tile_count);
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

/// Encode a heightmap after applying the global 2^n+1 trailing-edge convention
/// independently to each axis. The normalized logical grid is then tiled.
pub fn encode_map(
    data: &[u8],
    width: u32,
    height: u32,
    options: &TileOptions,
) -> Result<Vec<Vec<u8>>> {
    if width == 0 || height == 0 {
        return Err(Error::BadWidth(0));
    }
    let source_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("grid byte length overflow".into()))?;
    if data.len() != source_len {
        return Err(Error::BadDataLength {
            expected: source_len,
            got: data.len(),
        });
    }

    let normalized_width = normalize_edge_dimension(width);
    let normalized_height = normalize_edge_dimension(height);
    if normalized_width == width && normalized_height == height {
        return encode_tiles(data, width, height, options);
    }

    let normalized_len = (normalized_width as usize)
        .checked_mul(normalized_height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("normalized grid length overflow".into()))?;
    let mut normalized = vec![0u8; normalized_len];
    let src_row = (width as usize) * 4;
    let dst_row = (normalized_width as usize) * 4;
    for y in 0..normalized_height as usize {
        let src = y * src_row;
        let dst = y * dst_row;
        normalized[dst..dst + dst_row].copy_from_slice(&data[src..src + dst_row]);
    }
    encode_tiles(&normalized, normalized_width, normalized_height, options)
}

fn normalize_edge_dimension(value: u32) -> u32 {
    if value > 2 && (value - 1).is_power_of_two() {
        value - 1
    } else {
        value
    }
}

/// Decode a whole tape: blob 0 is metadata, blobs 1..N are tiles (row-major).
pub fn decode_tiles(blobs: &[Vec<u8>]) -> Result<Vec<DecodedTile>> {
    let first = blobs
        .first()
        .ok_or_else(|| Error::BadMetadata("empty tape".into()))?;
    let metadata = metadata::read_metadata(first)?;
    let tile_count = metadata.tile_count();
    let expected = 1 + tile_count;
    if blobs.len() != expected {
        return Err(Error::BadMetadata(format!(
            "expected {expected} blobs, got {}",
            blobs.len()
        )));
    }
    let mut out = Vec::with_capacity(tile_count);
    for ty in 0..metadata.count_y {
        for tx in 0..metadata.count_x {
            let idx = metadata
                .blob_index(tx, ty)
                .ok_or_else(|| Error::BadMetadata("tile coordinates out of range".into()))?;
            out.push(decode_tile(&blobs[idx], &metadata, tx, ty)?);
        }
    }
    Ok(out)
}

/// Decode all tiles and assemble the cropped logical heightmap.
pub fn decode_map(blobs: &[Vec<u8>]) -> Result<DecodedMap> {
    let first = blobs
        .first()
        .ok_or_else(|| Error::BadMetadata("empty tape".into()))?;
    let metadata = metadata::read_metadata(first)?;
    let tiles = decode_tiles(blobs)?;
    let out_len = (metadata.grid_width as usize)
        .checked_mul(metadata.grid_height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("logical grid byte length overflow".into()))?;
    let mut pixels = vec![0u8; out_len];

    for tile in tiles {
        let tile_x0 = (tile.tile_x as usize)
            .checked_mul(tile.width as usize)
            .ok_or_else(|| Error::BadMetadata("tile origin overflow".into()))?;
        let tile_y0 = (tile.tile_y as usize)
            .checked_mul(tile.height as usize)
            .ok_or_else(|| Error::BadMetadata("tile origin overflow".into()))?;
        let local_x0 = (tile.valid_x.start as usize) - tile_x0;
        let local_y0 = (tile.valid_y.start as usize) - tile_y0;
        let copy_width = tile.valid_x.end - tile.valid_x.start;
        let copy_height = tile.valid_y.end - tile.valid_y.start;
        for row in 0..copy_height as usize {
            let src = ((local_y0 + row) * tile.width as usize + local_x0) * 4;
            let dst = ((tile.valid_y.start as usize + row) * metadata.grid_width as usize
                + tile.valid_x.start as usize)
                * 4;
            let len = copy_width as usize * 4;
            pixels[dst..dst + len].copy_from_slice(&tile.pixels[src..src + len]);
        }
    }

    Ok(DecodedMap {
        width: metadata.grid_width,
        height: metadata.grid_height,
        pixels,
        metadata,
    })
}

/// Decode one tile record using the shared metadata and its coordinates.
pub fn decode_tile(
    record: &[u8],
    metadata: &Metadata,
    tile_x: u32,
    tile_y: u32,
) -> Result<DecodedTile> {
    metadata::validate(metadata)?;
    metadata
        .blob_index(tile_x, tile_y)
        .ok_or_else(|| Error::BadMetadata("tile coordinates out of range".into()))?;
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

    let width = metadata.tile_width;
    let height = metadata.tile_height;
    let (min_body, max_body) = tile_body_bounds(width, flags)?;
    if data_size_before < min_body || data_size_before > max_body {
        return Err(Error::BadDataLength {
            expected: max_body,
            got: data_size_before,
        });
    }

    let body = &record[TILE_HEADER_SIZE..];
    let body = if flags & FLAG_COMPRESSION_ZSTD != 0 {
        let decoded = compress::decompress_limited(body, FileCompress::Zstd, data_size_before)?;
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

    let x0 = (tile_x as u64) * (width as u64);
    let y0 = (tile_y as u64) * (height as u64);
    let x1 = ((tile_x as u64 + 1) * (width as u64)).min(metadata.grid_width as u64);
    let y1 = ((tile_y as u64 + 1) * (height as u64)).min(metadata.grid_height as u64);
    let valid_x = (x0 as u32)..(x1 as u32);
    let valid_y = (y0 as u32)..(y1 as u32);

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
    if !(MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&tile) || !tile.is_power_of_two() {
        return Err(Error::BadMetadata(format!(
            "tile size {tile} must be a power of two in {MIN_TILE_SIZE}..={MAX_TILE_SIZE}"
        )));
    }
    let bytes = (tile as u64)
        .checked_mul(tile as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::BadMetadata("tile byte length overflow".into()))?;
    if bytes > u32::MAX as u64 {
        return Err(Error::BadMetadata(format!(
            "tile size {tile} produces a body larger than u32"
        )));
    }
    if !(options.accuracy.is_finite() && options.accuracy >= 0.0) {
        return Err(Error::BadMetadata(
            "accuracy must be finite and >= 0".into(),
        ));
    }
    if !(options.h_scale.is_finite() && options.h_scale > 0.0) {
        return Err(Error::BadMetadata("h_scale must be finite and > 0".into()));
    }
    Ok(())
}

fn validate_tile_flags(flags: u16) -> Result<()> {
    let unknown = flags & !KNOWN_TILE_FLAGS;
    if unknown != 0 {
        return Err(Error::BadFlags(format!(
            "unknown tile flags {unknown:#06x}"
        )));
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
    let x0 = (tx as u64) * (tile as u64);
    let y0 = (ty as u64) * (tile as u64);
    let x_end = ((tx as u64 + 1) * (tile as u64)).min(logical_width as u64);
    let y_end = ((ty as u64 + 1) * (tile as u64)).min(logical_height as u64);

    let pixel_count = (tile as usize)
        .checked_mul(tile as usize)
        .ok_or_else(|| Error::BadMetadata("tile pixel count overflow".into()))?;
    let mut floats = vec![f32::NAN; pixel_count];

    for y in y0..y_end {
        for x in x0..x_end {
            let src = ((y as usize)
                .checked_mul(logical_width as usize)
                .and_then(|v| v.checked_add(x as usize))
                .and_then(|v| v.checked_mul(4)))
            .ok_or_else(|| Error::BadMetadata("source pixel index overflow".into()))?;
            let v = f32::from_le_bytes([data[src], data[src + 1], data[src + 2], data[src + 3]]);
            let dst = ((y - y0) as usize) * tile as usize + (x - x0) as usize;
            floats[dst] = v;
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
    if width > MAX_TILE_SIZE {
        return Err(Error::BadMetadata(format!(
            "QTQ tile width {width} exceeds {MAX_TILE_SIZE}"
        )));
    }
    let (floats, consumed) = if flags & FLAG_FLATTEN_OLS != 0 {
        if body.is_empty() {
            return Err(Error::BadFlatten("empty FLATTEN data".into()));
        }
        let devision_log2 = body[0];
        let expected_devision = flatten::devision_for_width(width)?;
        let expected_log2 = expected_devision.trailing_zeros() as u8;
        if devision_log2 != expected_log2 {
            return Err(Error::BadFlatten(format!(
                "devision_log2 {devision_log2} does not match width {width} (expected {expected_log2})"
            )));
        }
        let devision = 1u32 << devision_log2;
        let flatten_size = 1usize
            .checked_add(
                (devision as usize)
                    .checked_mul(devision as usize)
                    .and_then(|n| n.checked_mul(FLATTEN_SECTION_HEADER_SIZE))
                    .ok_or_else(|| Error::BadFlatten("FLATTEN header size overflow".into()))?,
            )
            .ok_or_else(|| Error::BadFlatten("FLATTEN header size overflow".into()))?;
        if body.len() < flatten_size {
            return Err(Error::BadFlatten("FLATTEN header too short".into()));
        }
        let (mut floats, consumed) = qtq::decompress_qtq_exact(&body[flatten_size..], width)?;
        flatten::unflatten_ols(&mut floats, width, &body[..flatten_size])?;
        (floats, flatten_size + consumed)
    } else {
        qtq::decompress_qtq_exact(body, width)?
    };
    if consumed != body.len() {
        return Err(Error::BadQtq(format!(
            "trailing bytes after QTQ tree: consumed {consumed} of {}",
            body.len()
        )));
    }

    let mut out = Vec::with_capacity(floats.len() * 4);
    for v in floats {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Minimum and maximum possible uncompressed body sizes for a tile. The QTQ
/// maximum assumes every 4x4 leaf uses FLOAT samples, which maximizes payload
/// plus per-leaf overhead.
fn tile_body_bounds(width: u32, flags: u16) -> Result<(usize, usize)> {
    let pixels = (width as usize)
        .checked_mul(width as usize)
        .ok_or_else(|| Error::BadMetadata("tile pixel count overflow".into()))?;
    if flags & FLAG_COMPRESSION_QTQ == 0 {
        let raw = pixels
            .checked_mul(4)
            .ok_or_else(|| Error::BadMetadata("raw tile size overflow".into()))?;
        return Ok((raw, raw));
    }

    let flatten_size = if flags & FLAG_FLATTEN_OLS != 0 {
        let devision = width / FLATTEN_SECTION_WIDTH;
        1usize
            .checked_add(
                (devision as usize)
                    .checked_mul(devision as usize)
                    .and_then(|n| n.checked_mul(FLATTEN_SECTION_HEADER_SIZE))
                    .ok_or_else(|| Error::BadMetadata("FLATTEN size overflow".into()))?,
            )
            .ok_or_else(|| Error::BadMetadata("FLATTEN size overflow".into()))?
    } else {
        0
    };
    let leaves = (width / MIN_BLOCK_SIZE) as usize;
    let leaf_count = leaves
        .checked_mul(leaves)
        .ok_or_else(|| Error::BadMetadata("QTQ leaf count overflow".into()))?;
    let max_qtq = pixels
        .checked_mul(4)
        .and_then(|n| n.checked_add(leaf_count))
        .and_then(|n| n.checked_add(QTQ_HEADER_SIZE))
        .ok_or_else(|| Error::BadMetadata("QTQ body size overflow".into()))?;
    let min_qtq = flatten_size
        .checked_add(QTQ_HEADER_SIZE + 1)
        .ok_or_else(|| Error::BadMetadata("QTQ body size overflow".into()))?;
    let max_body = flatten_size
        .checked_add(max_qtq)
        .ok_or_else(|| Error::BadMetadata("tile body size overflow".into()))?;
    Ok((min_qtq, max_body))
}

impl<R: Read + Seek> TileReader<R> {
    /// Open a tape and read only its metadata blob. Tile payloads remain unread.
    ///
    /// Blob 0 (metadata) is always verified. When `verify` is false, tile
    /// payload checksums are skipped; tile records carry no checksum of their
    /// own, so corruption of tile payloads goes undetected in that mode.
    pub fn open(src: R, verify: bool) -> Result<Self> {
        let mut reader = blob_tape::Reader::open(src).map_err(tape_err)?;
        let metadata_bytes = reader.read_blob(0).map_err(tape_err)?;
        let metadata = metadata::read_metadata(&metadata_bytes)?;
        let expected = 1 + metadata.tile_count();
        if reader.len() != expected {
            return Err(Error::BadMetadata(format!(
                "expected {expected} tape records, got {}",
                reader.len()
            )));
        }

        Ok(Self {
            reader,
            metadata,
            verify,
        })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Read and decode one tile, without reading any other tile payload.
    pub fn read_tile(&mut self, tile_x: u32, tile_y: u32) -> Result<DecodedTile> {
        let index = self
            .metadata
            .blob_index(tile_x, tile_y)
            .ok_or_else(|| Error::BadMetadata("tile coordinates out of range".into()))?;
        let record = read_blob_with(&mut self.reader, index, self.verify)?;
        decode_tile(&record, &self.metadata, tile_x, tile_y)
    }
}

impl<R: ReadAt> TileReader<R> {
    /// Positional variant of `read_tile`, usable concurrently through `&self`.
    pub fn read_tile_at(&self, tile_x: u32, tile_y: u32) -> Result<DecodedTile> {
        let index = self
            .metadata
            .blob_index(tile_x, tile_y)
            .ok_or_else(|| Error::BadMetadata("tile coordinates out of range".into()))?;
        let record = read_blob_at_with(&self.reader, index, self.verify)?;
        decode_tile(&record, &self.metadata, tile_x, tile_y)
    }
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

/// Read blob `index` fully into memory, verifying its checksum only if `verify`.
fn read_blob_with<R: Read + Seek>(
    reader: &mut blob_tape::Reader<R>,
    index: usize,
    verify: bool,
) -> Result<Vec<u8>> {
    let mut blob = reader.open_blob_with(index, verify).map_err(tape_err)?;
    let mut out = Vec::with_capacity(blob.len() as usize);
    blob.read_to_end(&mut out).map_err(tape_io_err)?;
    Ok(out)
}

/// Positional variant of `read_blob_with`, usable concurrently through `&self`.
fn read_blob_at_with<R: ReadAt>(
    reader: &blob_tape::Reader<R>,
    index: usize,
    verify: bool,
) -> Result<Vec<u8>> {
    let mut blob = reader.open_blob_at_with(index, verify).map_err(tape_err)?;
    let mut out = Vec::with_capacity(blob.len() as usize);
    blob.read_to_end(&mut out).map_err(tape_io_err)?;
    Ok(out)
}

/// Map an `io::Error` from a blob stream back to a crate error, preserving a
/// wrapped `blob_tape::Error` such as a payload checksum mismatch.
fn tape_io_err(e: std::io::Error) -> Error {
    if e.get_ref()
        .is_some_and(|inner| inner.is::<blob_tape::Error>())
    {
        tape_err(
            *e.into_inner()
                .unwrap()
                .downcast::<blob_tape::Error>()
                .unwrap(),
        )
    } else {
        tape_err(e.into())
    }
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
            .as_chunks::<4>()
            .0
            .iter()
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
        use std::io::Cursor;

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

    #[test]
    fn metadata_requires_exact_length() {
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            tile_width: 16,
            tile_height: 16,
            grid_width: 16,
            grid_height: 16,
            h_scale: 1.0,
        };
        let mut bytes = write_metadata(&m).unwrap();
        bytes.push(0);
        assert!(read_metadata(&bytes).is_err());
    }

    #[test]
    fn golden_raw_tile_header() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, 16, 16, &opts).unwrap();
        let record = &blobs[1];
        assert_eq!(record.len(), TILE_HEADER_SIZE + 16 * 16 * 4);
        assert_eq!(&record[0..2], &0u16.to_le_bytes());
        assert_eq!(&record[2..6], &(16u32 * 16 * 4).to_le_bytes());
        assert_eq!(&record[6..10], &0.0f32.to_le_bytes());
        assert_eq!(&record[10..14], &3.0f32.to_le_bytes());
    }

    #[test]
    fn flatten_tile_roundtrip() {
        let (w, h) = (32u32, 32u32);
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&((x * x + y * y) as f32).to_le_bytes());
            }
        }
        let opts = TileOptions {
            tile_size: 32,
            compress_qtq: true,
            file_compress: FileCompress::None,
            accuracy: 0.5,
            h_scale: 1.0,
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let flags = u16::from_le_bytes([blobs[1][0], blobs[1][1]]);
        assert_ne!(flags & FLAG_FLATTEN_OLS, 0);
        let tiles = decode_tiles(&blobs).unwrap();
        for y in 0..h {
            for x in 0..w {
                let got = local_float(&tiles[0], x, y);
                let expected = (x * x + y * y) as f32;
                assert!((got - expected).abs() < 2.0);
            }
        }
    }

    #[test]
    fn qtq_zstd_mixed_holes_and_padding() {
        let (w, h) = (20u32, 20u32);
        let mut data = make_grid(w, h);
        data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        data[4 * 7..4 * 8].copy_from_slice(&f32::NAN.to_le_bytes());
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: true,
            file_compress: FileCompress::Zstd,
            accuracy: 0.05,
            h_scale: 1.0,
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let tiles = decode_tiles(&blobs).unwrap();
        assert_eq!(tiles.len(), 4);
        assert!(local_float(&tiles[0], 0, 0).is_nan());
        assert!(local_float(&tiles[0], 7, 0).is_nan());
        let last = &tiles[3];
        assert!(local_float(last, 4, 4).is_nan());
        assert!((last.min_height - 3.2).abs() < 0.001);
        assert!((last.max_height - 3.8).abs() < 0.001);
    }

    #[test]
    fn malformed_flatten_division_is_rejected() {
        let mut data = Vec::new();
        for y in 0..16 {
            for x in 0..16 {
                data.extend_from_slice(&((x * x + y * y) as f32).to_le_bytes());
            }
        }
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: true,
            file_compress: FileCompress::None,
            accuracy: 0.5,
            h_scale: 1.0,
        };
        let blobs = encode_tiles(&data, 16, 16, &opts).unwrap();
        let mut record = blobs[1].clone();
        let flags = u16::from_le_bytes([record[0], record[1]]);
        assert_ne!(flags & FLAG_FLATTEN_OLS, 0);
        record[TILE_HEADER_SIZE] = 5; // devision 32, invalid for a 16-pixel tile
        let metadata = read_metadata(&blobs[0]).unwrap();
        let err = decode_tile(&record, &metadata, 0, 0).unwrap_err();
        assert!(
            matches!(err, Error::BadFlatten(_)),
            "expected canonical-division validation, got {err:?}"
        );
    }

    #[test]
    fn qtq_trailing_garbage_is_rejected() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: true,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, 16, 16, &opts).unwrap();
        let mut record = blobs[1].clone();
        record.push(0xAA);
        let new_size = (record.len() - TILE_HEADER_SIZE) as u32;
        record[2..6].copy_from_slice(&new_size.to_le_bytes());
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert!(decode_tile(&record, &metadata, 0, 0).is_err());
    }

    #[test]
    fn zstd_trailing_garbage_is_rejected() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, 16, 16, &opts).unwrap();
        let mut record = blobs[1].clone();
        record.push(0xAA);
        let metadata = read_metadata(&blobs[0]).unwrap();
        let err = decode_tile(&record, &metadata, 0, 0).unwrap_err();
        assert!(matches!(err, Error::Compression(_)));
    }

    #[test]
    fn declared_size_is_checked_before_zstd_decode() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, 16, 16, &opts).unwrap();
        let mut record = blobs[1].clone();
        record[2..6].copy_from_slice(&u32::MAX.to_le_bytes());
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert!(decode_tile(&record, &metadata, 0, 0).is_err());
    }

    #[test]
    fn invalid_direct_metadata_and_coordinates_are_rejected() {
        let mut m = Metadata {
            count_x: 1,
            count_y: 1,
            tile_width: 16,
            tile_height: 16,
            grid_width: 16,
            grid_height: 16,
            h_scale: 1.0,
        };
        assert_eq!(m.tile_count(), 1);
        assert_eq!(m.blob_index(0, 0), Some(1));
        assert_eq!(m.blob_index(1, 0), None);
        assert!(decode_tile(&[], &m, 1, 0).is_err());
        m.tile_width = 0;
        m.tile_height = 0;
        assert!(decode_tile(&[], &m, 0, 0).is_err());
    }

    #[test]
    fn tile_reader_random_access() {
        use std::io::Cursor;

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
        let mut reader = TileReader::open(file, true).unwrap();
        assert_eq!(reader.metadata().count_x, 3);
        let tile = reader.read_tile(2, 1).unwrap();
        assert_eq!((tile.tile_x, tile.tile_y), (2, 1));
        let tile_at = reader.read_tile_at(0, 0).unwrap();
        assert_eq!((tile_at.tile_x, tile_at.tile_y), (0, 0));
        assert!(reader.read_tile(3, 0).is_err());
    }

    #[test]
    fn tile_reader_checksum_verification_toggle() {
        use std::io::Cursor;

        let (w, h) = (16u32, 16u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();

        // Corrupt one byte of the tile body (past the 14-byte clear header). A
        // raw body decodes fine, so only the blob-tape CRC32C distinguishes a
        // corrupted payload.
        let mut bytes = write_tape(Cursor::new(Vec::new()), &blobs)
            .unwrap()
            .into_inner();
        let payload_offset = {
            let probe = blob_tape::Reader::open(Cursor::new(bytes.clone())).unwrap();
            probe.records()[1].offset as usize
        };
        bytes[payload_offset + TILE_HEADER_SIZE] ^= 0xFF;

        // Default open() verifies: the corrupted payload must be rejected.
        let mut verified = TileReader::open(Cursor::new(bytes.clone()), true).unwrap();
        assert!(verified.read_tile(0, 0).is_err());

        // Opt-in verify=false skips the check and decodes the raw body.
        let mut unchecked = TileReader::open(Cursor::new(bytes.clone()), false).unwrap();
        assert!(unchecked.read_tile(0, 0).is_ok());

        // The positional variant honors the same flag.
        let unchecked_at = TileReader::open(Cursor::new(bytes), false).unwrap();
        assert!(unchecked_at.read_tile_at(0, 0).is_ok());
    }

    #[test]
    fn whole_map_assembly_and_edge_normalization() {
        let data = make_grid(17, 17);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_map(&data, 17, 17, &opts).unwrap();
        let map = decode_map(&blobs).unwrap();
        assert_eq!((map.width, map.height), (16, 16));
        for y in 0..16 {
            for x in 0..16 {
                let idx = ((y * 16 + x) as usize) * 4;
                let got = f32::from_le_bytes([
                    map.pixels[idx],
                    map.pixels[idx + 1],
                    map.pixels[idx + 2],
                    map.pixels[idx + 3],
                ]);
                assert_eq!(got, (x + y) as f32 * 0.1);
            }
        }
    }

    #[test]
    fn whole_map_crops_rectangular_padding() {
        let (w, h) = (20u32, 12u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            tile_size: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = encode_tiles(&data, w, h, &opts).unwrap();
        let map = decode_map(&blobs).unwrap();
        assert_eq!(map.pixels.len(), (w * h * 4) as usize);
        assert_eq!(map.pixels, data);
    }

    #[test]
    fn oversized_options_and_metadata_are_rejected_before_allocation() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            tile_size: 8192,
            ..Default::default()
        };
        assert!(encode_tiles(&data, 16, 16, &opts).is_err());
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            tile_width: 8192,
            tile_height: 8192,
            grid_width: 16,
            grid_height: 16,
            h_scale: 1.0,
        };
        assert!(write_metadata(&m).is_err());
        assert!(encode_tiles(&[], u32::MAX, u32::MAX, &TileOptions::default()).is_err());
    }
}
