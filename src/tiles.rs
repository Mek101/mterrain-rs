//! Tiled heightmap storage: per-tile records and whole-map encode/decode.
//!
//! Layout:
//! - blob 0: 48-byte metadata (`Metadata`).
//! - blobs 1..N: one tile record each, grouped by LOD level in increasing
//!   `lod` order and row-major within a level. A tile record is a 14-byte
//!   clear header followed by the optionally Zstd-compressed body.

use std::io::{Read, Seek};
use std::ops::Range;

use blob_table::ReadAt;

use crate::compress;
use crate::format::{
    FLAG_COMPRESSION_QTQ, FLAG_COMPRESSION_ZSTD, FLAG_FLATTEN_OLS, FLATTEN_SECTION_HEADER_SIZE,
    FLATTEN_SECTION_WIDTH, FileCompress, MAX_LOD, MAX_TILE_SIZE, METADATA_SIZE, MIN_BLOCK_SIZE,
    MIN_TILE_SIZE, QTQ_HEADER_SIZE, TILE_HEADER_SIZE,
};
use crate::heightmap;
use crate::metadata::{self, LevelInfo, Metadata};
use crate::qtq;
use crate::{Error, Result};

const KNOWN_TILE_FLAGS: u16 = FLAG_FLATTEN_OLS | FLAG_COMPRESSION_QTQ | FLAG_COMPRESSION_ZSTD;

/// Options controlling tiled heightmap encoding.
#[derive(Debug, Clone)]
pub struct TileOptions {
    /// Level-0 stored tile width/height in pixels (power of two, >= 16),
    /// including the halo border. Level `k` uses `stored_side >> k`; its
    /// unique logical core is `(stored_side >> k) - border`.
    pub stored_side: u32,
    /// Total halo border in pixels across each axis, constant across LOD levels.
    pub border: u8,
    /// Maximum absolute height error for QTQ quantization (finite, `>= 0`;
    /// `0` is lossless).
    pub accuracy: f32,
    /// Whether tiles use QTQ quadtree compression (otherwise raw f32).
    pub compress_qtq: bool,
    /// Per-tile file compression (Zstd recommended for independent tiles).
    pub file_compress: FileCompress,
    /// World units per pixel vertically, stored in the metadata.
    pub vertical_scale: f32,
    /// World units per pixel horizontally, stored in the metadata.
    pub horizontal_scale: f32,
    /// Sea-level height in world units, stored in the metadata;
    pub height_offset: f32,
    /// LOD levels to store, as exponents: level `k` is the map box-resampled
    /// to the level's target grid. Must be strictly increasing, start with 0
    /// and not exceed `MAX_LOD`; each `k` must keep `stored_side >> k >=
    /// MIN_TILE_SIZE` and `stored_side >> k > border`.
    pub lod_levels: Vec<u8>,
    /// Treat a `2^n + 1` width or height as a Godot-style map whose last
    /// column/row duplicates its neighbour, and drop it: the metadata then
    /// records `2^n`, and the caller must feed tiles of the trimmed map.
    /// Applied per axis, so e.g. a 129-pixel-wide map of any height becomes
    /// 128 wide. Set to `false` to keep every dimension as given.
    pub trim_two_plus_one_edge: bool,
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            stored_side: 64,
            border: 0,
            accuracy: 0.02,
            compress_qtq: true,
            file_compress: FileCompress::Zstd,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_levels: vec![0],
            trim_two_plus_one_edge: true,
        }
    }
}

impl TileOptions {
    /// Logical tile size: the unique (non-halo) core of each tile.
    pub fn logical_size(&self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// Validate `lod_levels` and convert it to the metadata bitmask.
    fn lod_mask(&self) -> Result<u16> {
        if self.lod_levels.first() != Some(&0) {
            return Err(Error::InvalidArgument(
                "lod_levels must start with level 0".into(),
            ));
        }

        let mut mask = 0u16;
        let mut prev: Option<u8> = None;
        for &lod in &self.lod_levels {
            if lod > MAX_LOD {
                return Err(Error::InvalidArgument(format!(
                    "lod {lod} exceeds the maximum {MAX_LOD}"
                )));
            }

            if prev.is_some_and(|p| lod <= p) {
                return Err(Error::InvalidArgument(
                    "lod_levels must be strictly increasing".into(),
                ));
            }

            prev = Some(lod);
            mask |= 1 << lod;
        }

        Ok(mask)
    }
}

/// A decoded tile: the full stored grid plus the valid (cropped) extents.
#[derive(Debug, Clone)]
pub struct DecodedTile {
    /// LOD level of this tile (0 = full resolution).
    pub lod: u8,
    pub tile_x: u32,
    pub tile_y: u32,
    /// Stored tile side length in pixels (includes the halo border), already
    /// halved for this tile's LOD.
    pub stored_side: u32,
    /// Total halo border in pixels across each axis (constant across LOD levels).
    pub border: u8,
    /// Valid column range within the level's logical grid (level pixels).
    pub valid_x: Range<u32>,
    /// Valid row range within the level's logical grid (level pixels).
    pub valid_y: Range<u32>,
    pub min_height: f32,
    pub max_height: f32,
    /// Full stored tile as `stored_side * stored_side * 4` little-endian
    /// f32 bytes.
    pub pixels: Vec<u8>,
}

impl DecodedTile {
    /// Logical tile side size: the unique (non-halo) core of this tile.
    pub fn logical_side(&self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// Copy the stored tile out as `stored_side * stored_side` f32 heights
    /// (NaN = hole).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
}

/// A blob-table reader that fetches only the requested tile payloads.
#[derive(Debug)]
pub struct TileReader<R> {
    reader: blob_table::Reader<R>,
    metadata: Metadata,
    /// Whether `read_tile` / `read_tile_at` verify each tile payload's
    /// blob-table CRC32C. Metadata (blob 0) is always verified.
    verify: bool,
}

/// Streaming tiled writer.
///
/// Feed exactly `metadata().all_tile_count()` full tiles level by level
/// (increasing `lod`), row-major within each level, and finalize with `finish`;
/// Each tile is added by coordinates with `add_tile_at` / `add_tile_f32_at`, in
/// any order; every tile must be stored exactly once.
///
/// Adding a duplicate tile or calling `finish` early returns
/// [`Error::WriterState`].
pub struct TileWriter<W: std::io::Write + Seek> {
    writer: blob_table::Writer<W>,
    options: TileOptions,
    metadata: Metadata,
    total: u32,
}

impl<W: std::io::Write + Seek> TileWriter<W> {
    /// Applies the 2^n+1 trailing-edge trim to `width` / `height` if
    /// `options.trim_two_plus_one_edge` is set, writes the metadata blob, and
    /// returns a writer that must be fed exactly `metadata().all_tile_count()`
    /// full tiles: every tile of each level in `options.lod_levels`, each one
    /// exactly once.
    pub fn new(dst: W, width: u32, height: u32, options: TileOptions) -> Result<Self> {
        validate_options(&options)?;
        let lod_mask = options.lod_mask()?;
        let (width, height) = if options.trim_two_plus_one_edge {
            (
                normalize_edge_dimension(width),
                normalize_edge_dimension(height),
            )
        } else {
            (width, height)
        };
        if width == 0 || height == 0 {
            return Err(Error::BadDimensions { width, height });
        }

        let logical = options.logical_size();
        let count_x = width.div_ceil(logical);
        let count_y = height.div_ceil(logical);
        let metadata = Metadata {
            count_x,
            count_y,
            stored_side: options.stored_side,
            border: options.border,
            grid_width: width,
            grid_height: height,
            vertical_scale: options.vertical_scale,
            horizontal_scale: options.horizontal_scale,
            height_offset: options.height_offset,
            lod_mask,
        };
        metadata::validate(&metadata)?;

        let tile_count = metadata.all_tile_count();
        let total = u32::try_from(tile_count)
            .map_err(|_| Error::InvalidArgument("too many tiles".into()))?;
        let record_count = u32::try_from(1usize + tile_count)
            .map_err(|_| Error::InvalidArgument("too many table records".into()))?;
        let mut writer = blob_table::Writer::new(dst, record_count).map_err(table_err)?;
        writer
            .add_blob(&metadata::write_metadata(&metadata)?)
            .map_err(table_err)?;

        Ok(Self {
            writer,
            options,
            metadata,
            total,
        })
    }

    /// Metadata written to blob 0, including the per-level geometry.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Encode and store one full tile at `(lod, tile_x, tile_y)`, in any order.
    /// `data` is `stored_side * stored_side * 4` bytes of little-endian f32;
    /// edge tiles must be padded with NaN holes by the caller.
    pub fn add_tile_at(&mut self, lod: u8, tile_x: u32, tile_y: u32, data: &[u8]) -> Result<()> {
        self.add_tile_f32_at(lod, tile_x, tile_y, &heightmap::from_le_bytes(data)?)
    }

    /// [`TileWriter::add_tile_at`] for f32 samples: `data` holds
    /// `stored_side * stored_side` heights (NaN = hole).
    pub fn add_tile_f32_at(
        &mut self,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        data: &[f32],
    ) -> Result<()> {
        let blob = self.tile_blob(lod, tile_x, tile_y)?;
        if self.writer.has_blob_at(blob) {
            return Err(Error::WriterState(format!(
                "tile ({tile_x}, {tile_y}) of LOD level {lod} has already been written"
            )));
        }

        let record = self.encode_tile_f32(lod, data)?;
        self.writer.add_blob_at(blob, &record).map_err(table_err)?;

        Ok(())
    }

    /// Resolve a tile's blob-table slot. Metadata occupies slot 0, so the
    /// 1-based blob index from the metadata is the slot index itself.
    fn tile_blob(&self, lod: u8, tile_x: u32, tile_y: u32) -> Result<usize> {
        self.metadata
            .blob_index(lod, tile_x, tile_y)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "tile ({tile_x}, {tile_y}) of LOD level {lod} is not part of this table"
                ))
            })
    }

    /// Validate a tile payload for `lod` and encode it into one tile record.
    fn encode_tile_f32(&self, lod: u8, data: &[f32]) -> Result<Vec<u8>> {
        let stored_side = self.options.stored_side >> lod;
        let expected = (stored_side as usize) * (stored_side as usize);
        if data.len() != expected {
            return Err(Error::BadDataLength {
                expected,
                got: data.len(),
            });
        }

        encode_tile_floats(data, &self.options, stored_side)
    }

    /// Finalize the table index and return the sink.
    pub fn finish(self) -> Result<W> {
        let written = self.writer.written();

        if written != self.total + 1 {
            return Err(Error::WriterState(format!(
                "finish called after {} of {} tiles",
                written.saturating_sub(1),
                self.total
            )));
        }

        self.writer.finish().map_err(table_err)
    }
}

fn normalize_edge_dimension(value: u32) -> u32 {
    if value > 2 && (value - 1).is_power_of_two() {
        value - 1
    } else {
        value
    }
}

/// Decode one tile record using the shared metadata, its level and its
/// coordinates within that level.
pub fn decode_tile(
    record: &[u8],
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
) -> Result<DecodedTile> {
    metadata::validate(metadata)?;

    let level = locate_tile(metadata, lod, tile_x, tile_y)?.0;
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

    let width = metadata.stored_side >> lod;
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
        heightmap::to_le_bytes(&heightmap::decode_body(&body, width, flags)?)
    } else {
        // Raw f32 body: already in output form (length bounded above).
        body
    };

    let logical = width - metadata.border as u32;
    let x0 = (tile_x as u64) * (logical as u64);
    let y0 = (tile_y as u64) * (logical as u64);
    let x1 = ((tile_x as u64 + 1) * (logical as u64)).min(level.grid_width as u64);
    let y1 = ((tile_y as u64 + 1) * (logical as u64)).min(level.grid_height as u64);
    let valid_x = (x0 as u32)..(x1 as u32);
    let valid_y = (y0 as u32)..(y1 as u32);

    Ok(DecodedTile {
        lod,
        tile_x,
        tile_y,
        stored_side: width,
        border: metadata.border,
        valid_x,
        valid_y,
        min_height,
        max_height,
        pixels,
    })
}

/// Resolve a tile's level and blob index, rejecting a missing level or
/// out-of-range coordinates.
fn locate_tile(
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
) -> Result<(LevelInfo, usize)> {
    let level = metadata
        .level(lod)
        .ok_or_else(|| Error::InvalidArgument(format!("LOD level {lod} is not stored")))?;
    let index = metadata
        .blob_index(lod, tile_x, tile_y)
        .ok_or_else(|| Error::InvalidArgument("tile coordinates out of range".into()))?;

    Ok((level, index))
}

fn validate_options(options: &TileOptions) -> Result<()> {
    let tile = options.stored_side;
    if !(MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&tile) || !tile.is_power_of_two() {
        return Err(Error::InvalidArgument(format!(
            "stored tile size {tile} must be a power of two in {MIN_TILE_SIZE}..={MAX_TILE_SIZE}"
        )));
    }

    if u32::from(options.border) >= tile {
        return Err(Error::InvalidArgument(format!(
            "border {} must leave at least one logical pixel (border < stored size {tile})",
            options.border
        )));
    }

    qtq::validate_accuracy(options.accuracy)?;
    if !(options.vertical_scale.is_finite() && options.vertical_scale > 0.0) {
        return Err(Error::InvalidArgument(
            "vertical_scale must be finite and > 0".into(),
        ));
    }
    if !(options.horizontal_scale.is_finite() && options.horizontal_scale > 0.0) {
        return Err(Error::InvalidArgument(
            "horizontal_scale must be finite and > 0".into(),
        ));
    }
    if !options.height_offset.is_finite() {
        return Err(Error::InvalidArgument(
            "height_offset must be finite".into(),
        ));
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

fn encode_tile_floats(floats: &[f32], options: &TileOptions, tile: u32) -> Result<Vec<u8>> {
    let encoded = heightmap::encode_body(floats, tile, options.accuracy, options.compress_qtq)?;
    let mut flags = encoded.flags;
    let mut body = encoded.body;

    // Tiles are at most MAX_TILE_SIZE^2 * 4 = 64 MiB, so this always fits.
    let data_size_before = u32::try_from(body.len())
        .map_err(|_| Error::Unsupported("tile body larger than u32".into()))?;
    if options.file_compress == FileCompress::Zstd {
        body = compress::compress(&body, FileCompress::Zstd)?;
        flags |= FLAG_COMPRESSION_ZSTD;
    }

    let mut record = Vec::with_capacity(TILE_HEADER_SIZE + body.len());
    record.extend_from_slice(&flags.to_le_bytes());
    record.extend_from_slice(&data_size_before.to_le_bytes());
    record.extend_from_slice(&encoded.min.to_le_bytes());
    record.extend_from_slice(&encoded.max.to_le_bytes());
    record.extend_from_slice(&body);
    Ok(record)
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

/// Absolute upper bound for one tile record on disk: the clear header, the
/// decoder's maximum body for the largest tile, and Zstd's compression bound.
fn max_tile_record_size() -> usize {
    let flags = FLAG_COMPRESSION_QTQ | FLAG_FLATTEN_OLS;
    let (_, max_body) =
        tile_body_bounds(MAX_TILE_SIZE, flags).expect("maximum tile bounds are valid");
    TILE_HEADER_SIZE + zstd::zstd_safe::compress_bound(max_body)
}

impl<R: Read + Seek> TileReader<R> {
    /// Open a table and read only its metadata blob. Tile payloads remain unread.
    ///
    /// Blob 0 (metadata) is always verified. When `verify` is false, tile
    /// payload checksums are skipped; tile records carry no checksum of their
    /// own, so corruption of tile payloads goes undetected in that mode.
    pub fn open(src: R, verify: bool) -> Result<Self> {
        let mut reader = blob_table::Reader::open(src).map_err(table_err)?;
        let metadata_len = reader
            .records()
            .first()
            .map(|r| r.length as usize)
            .ok_or_else(|| Error::BadMetadata("empty table".into()))?;
        if metadata_len != METADATA_SIZE {
            return Err(Error::BadMetadata(format!(
                "metadata blob length {metadata_len}, expected {METADATA_SIZE}"
            )));
        }

        let metadata_bytes = reader.read_blob(0, true).map_err(table_err)?;
        let metadata = metadata::read_metadata(&metadata_bytes)?;
        let expected = 1 + metadata.all_tile_count();
        if reader.len() != expected {
            return Err(Error::BadMetadata(format!(
                "expected {expected} table records, got {}",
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

    /// Read and decode tile `(tile_x, tile_y)` of level `lod`, without reading
    /// any other tile payload.
    pub fn read_tile(&mut self, lod: u8, tile_x: u32, tile_y: u32) -> Result<DecodedTile> {
        let (_, index) = locate_tile(&self.metadata, lod, tile_x, tile_y)?;
        let blob = self
            .reader
            .open_blob(index, self.verify)
            .map_err(table_err)?;
        let record = read_blob_stream(blob, max_tile_record_size())?;
        decode_tile(&record, &self.metadata, lod, tile_x, tile_y)
    }
}

impl<R: ReadAt> TileReader<R> {
    /// Positional variant of `read_tile`, usable concurrently through `&self`.
    pub fn read_tile_at(&self, lod: u8, tile_x: u32, tile_y: u32) -> Result<DecodedTile> {
        let (_, index) = locate_tile(&self.metadata, lod, tile_x, tile_y)?;
        let blob = self
            .reader
            .open_blob_at(index, self.verify)
            .map_err(table_err)?;

        let record = read_blob_stream(blob, max_tile_record_size())?;
        decode_tile(&record, &self.metadata, lod, tile_x, tile_y)
    }
}

fn table_err(e: blob_table::Error) -> Error {
    Error::Table(e)
}

/// Drain a blob stream up to `max` bytes, mapping wrapped blob-table errors
/// back to the crate error. Rejects streams that exceed the limit.
fn read_blob_stream(blob: impl Read, max: usize) -> Result<Vec<u8>> {
    let mut limited = blob.take((max as u64).saturating_add(1));
    let mut out = Vec::new();
    limited.read_to_end(&mut out).map_err(table_io_err)?;
    if out.len() > max {
        return Err(Error::BadDataLength {
            expected: max,
            got: out.len(),
        });
    }
    Ok(out)
}

/// Map an `io::Error` from a blob stream back to a crate error, preserving a
/// wrapped `blob_table::Error` such as a payload checksum mismatch.
fn table_io_err(e: std::io::Error) -> Error {
    if e.get_ref()
        .is_some_and(|inner| inner.is::<blob_table::Error>())
    {
        table_err(
            *e.into_inner()
                .unwrap()
                .downcast::<blob_table::Error>()
                .unwrap(),
        )
    } else {
        table_err(e.into())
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
        let idx = ((ly * tile.stored_side + lx) as usize) * 4;
        f32::from_le_bytes([
            tile.pixels[idx],
            tile.pixels[idx + 1],
            tile.pixels[idx + 2],
            tile.pixels[idx + 3],
        ])
    }

    fn level_float(data: &[u8], width: u32, x: u32, y: u32) -> f32 {
        let idx = ((y * width + x) as usize) * 4;
        f32::from_le_bytes([data[idx], data[idx + 1], data[idx + 2], data[idx + 3]])
    }

    fn decode_all(blobs: &[Vec<u8>]) -> Vec<DecodedTile> {
        let metadata = read_metadata(&blobs[0]).unwrap();
        let mut out = Vec::with_capacity(metadata.all_tile_count());
        for ty in 0..metadata.count_y {
            for tx in 0..metadata.count_x {
                let idx = metadata.blob_index(0, tx, ty).unwrap();
                out.push(decode_tile(&blobs[idx], &metadata, 0, tx, ty).unwrap());
            }
        }
        out
    }

    /// Encode a logical grid into table bytes by feeding `TileWriter` full,
    /// NaN-padded tiles in row-major order.
    fn encode_grid(data: &[u8], width: u32, height: u32, opts: &TileOptions) -> Vec<u8> {
        use std::io::Cursor;

        let src_width = width;
        let width = normalize_edge_dimension(width);
        let height = normalize_edge_dimension(height);
        let tile = opts.stored_side;
        let mut writer =
            TileWriter::new(Cursor::new(Vec::new()), width, height, opts.clone()).unwrap();

        let nan = f32::NAN.to_le_bytes();
        for ty in 0..height.div_ceil(tile) {
            for tx in 0..width.div_ceil(tile) {
                let mut tile_data = vec![0u8; (tile * tile * 4) as usize];
                for chunk in tile_data.as_chunks_mut::<4>().0 {
                    *chunk = nan;
                }

                let x0 = tx * tile;
                let y0 = ty * tile;
                let x_end = ((tx + 1) * tile).min(width);
                let y_end = ((ty + 1) * tile).min(height);
                for y in y0..y_end {
                    for x in x0..x_end {
                        let src = ((y * src_width + x) as usize) * 4;
                        let dst = (((y - y0) * tile + (x - x0)) as usize) * 4;
                        tile_data[dst..dst + 4].copy_from_slice(&data[src..src + 4]);
                    }
                }
                writer.add_tile_at(0, tx, ty, &tile_data).unwrap();
            }
        }
        writer.finish().unwrap().into_inner()
    }

    /// Encode a logical grid with a halo into table bytes. Each stored tile is
    /// `stored_side` pixels; its logical core is `stored_side - border`, split
    /// `border / 2` halo pixels on the left/top and the rest on the right/bottom.
    /// Any stored pixel mapping outside the map is NaN.
    fn encode_bordered_grid(data: &[u8], width: u32, height: u32, opts: &TileOptions) -> Vec<u8> {
        use std::io::Cursor;

        let src_width = width;
        let width = normalize_edge_dimension(width);
        let height = normalize_edge_dimension(height);
        let stored = opts.stored_side;
        let left = opts.border as u32 / 2;
        let logical = opts.logical_size();
        let nan = f32::NAN.to_le_bytes();
        let mut writer =
            TileWriter::new(Cursor::new(Vec::new()), width, height, opts.clone()).unwrap();

        for ty in 0..height.div_ceil(logical) {
            for tx in 0..width.div_ceil(logical) {
                let mut tile_data = vec![0u8; (stored * stored * 4) as usize];
                for chunk in tile_data.as_chunks_mut::<4>().0 {
                    *chunk = nan;
                }
                for sy in 0..stored {
                    for sx in 0..stored {
                        let gx = (tx as i64) * (logical as i64) + (sx as i64) - (left as i64);
                        let gy = (ty as i64) * (logical as i64) + (sy as i64) - (left as i64);
                        if gx >= 0 && gy >= 0 && (gx as u32) < width && (gy as u32) < height {
                            let src = ((gy as u32 * src_width + gx as u32) as usize) * 4;
                            let dst = ((sy * stored + sx) as usize) * 4;
                            tile_data[dst..dst + 4].copy_from_slice(&data[src..src + 4]);
                        }
                    }
                }
                writer.add_tile_at(0, tx, ty, &tile_data).unwrap();
            }
        }
        writer.finish().unwrap().into_inner()
    }

    fn table_blobs(table: &[u8]) -> Vec<Vec<u8>> {
        use std::io::Cursor;

        let mut reader = blob_table::Reader::open(Cursor::new(table.to_vec())).unwrap();
        let mut blobs = Vec::with_capacity(reader.len());
        for i in 0..reader.len() {
            blobs.push(reader.read_blob(i, true).unwrap());
        }
        blobs
    }

    #[test]
    fn tile_reader_rejects_non_48_byte_metadata() {
        use std::io::Cursor;

        let mut writer = blob_table::Writer::new(Cursor::new(Vec::new()), 1).unwrap();
        writer.add_blob(&[0u8; 49]).unwrap();
        let table = writer.finish().unwrap().into_inner();
        assert!(TileReader::open(Cursor::new(table), true).is_err());
    }

    #[test]
    fn read_blob_stream_enforces_limit() {
        struct Endless;
        impl std::io::Read for Endless {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                buf.fill(0xAA);
                Ok(buf.len())
            }
        }
        let err = read_blob_stream(Endless, 16).unwrap_err();
        assert!(matches!(err, Error::BadDataLength { .. }));
    }

    #[test]
    fn max_tile_record_size_covers_decoder_max() {
        let flags = FLAG_COMPRESSION_QTQ | FLAG_FLATTEN_OLS;
        let (_, max_body) = tile_body_bounds(MAX_TILE_SIZE, flags).unwrap();
        assert!(max_tile_record_size() >= TILE_HEADER_SIZE + max_body);
        assert!(
            max_tile_record_size() >= TILE_HEADER_SIZE + zstd::zstd_safe::compress_bound(max_body)
        );
        // Regression: the previous fixed cap was 10 bytes short of the decoder max.
        assert!(max_tile_record_size() >= 69_206_040);
    }

    #[test]
    fn read_blob_stream_accepts_exact_limit() {
        struct Counted(usize);
        impl std::io::Read for Counted {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.0 == 0 {
                    return Ok(0);
                }
                let n = buf.len().min(self.0);
                buf[..n].fill(0);
                self.0 -= n;
                Ok(n)
            }
        }
        assert_eq!(read_blob_stream(Counted(16), 16).unwrap().len(), 16);
        assert!(read_blob_stream(Counted(17), 16).is_err());
    }

    #[test]
    fn metadata_roundtrip() {
        let m = Metadata {
            count_x: 4,
            count_y: 2,
            stored_side: 64,
            border: 0,
            grid_width: 250,
            grid_height: 120,
            vertical_scale: 2.5,
            horizontal_scale: 2.5,
            height_offset: 0.0,
            lod_mask: 0b101,
        };
        let bytes = write_metadata(&m).unwrap();
        assert_eq!(bytes.len(), 48);
        assert_eq!(&bytes[0..4], &[0x4D, 0x54, 0x49, 0x4C]);
        assert_eq!(bytes[4], 3); // metadata version
        assert_eq!(bytes[30], 0); // row-major layout
        assert_eq!(bytes[31], 0); // border
        assert_eq!(&bytes[40..42], &0b101u16.to_le_bytes()); // lod_mask
        assert!(bytes[42..48].iter().all(|&b| b == 0));
        assert_eq!(read_metadata(&bytes).unwrap(), m);
    }

    fn lod_metadata() -> Metadata {
        Metadata {
            count_x: 5, // ceil(250 / 60)
            count_y: 2, // ceil(120 / 60)
            stored_side: 64,
            border: 4,
            grid_width: 250,
            grid_height: 120,
            vertical_scale: 1.0,
            horizontal_scale: 2.0,
            height_offset: 0.0,
            lod_mask: 0b111,
        }
    }

    #[test]
    fn metadata_rejects_bad_lod_fields() {
        let good = write_metadata(&lod_metadata()).unwrap();

        let mut v1 = good.clone();
        v1[4] = 1;
        let err = read_metadata(&v1).unwrap_err();
        assert!(matches!(err, Error::BadMetadata(ref s) if s.contains("version")));

        let mut no_l0 = good.clone();
        no_l0[40..42].copy_from_slice(&0b100u16.to_le_bytes());
        assert!(read_metadata(&no_l0).is_err());

        for i in 42..48 {
            let mut reserved = good.clone();
            reserved[i] = 1;
            assert!(read_metadata(&reserved).is_err(), "reserved byte {i}");
        }

        let m = Metadata {
            lod_mask: 0,
            ..lod_metadata()
        };
        assert!(write_metadata(&m).is_err());
    }

    #[test]
    fn level_geometry_and_blob_index() {
        let m = lod_metadata();
        let levels: Vec<LevelInfo> = m.levels().collect();
        assert_eq!(
            levels,
            vec![
                LevelInfo {
                    lod: 0,
                    factor: 1,
                    stored_side: 64,
                    logical: 60,
                    grid_width: 300,
                    grid_height: 120,
                    first_blob: 1,
                },
                LevelInfo {
                    lod: 1,
                    factor: 2,
                    stored_side: 32,
                    logical: 28,
                    grid_width: 140,
                    grid_height: 56,
                    first_blob: 11,
                },
                LevelInfo {
                    lod: 2,
                    factor: 4,
                    stored_side: 16,
                    logical: 12,
                    grid_width: 60,
                    grid_height: 24,
                    first_blob: 21,
                },
            ]
        );
        assert_eq!(m.all_tile_count(), 30);
        assert_eq!(m.level(1).map(|l| l.lod), Some(1));
        assert_eq!(m.level(16), None);
        assert_eq!(m.blob_index(0, 4, 1), Some(10));
        assert_eq!(m.blob_index(1, 0, 0), Some(11));
        assert_eq!(m.blob_index(1, 4, 1), Some(20));
        assert_eq!(m.blob_index(2, 0, 0), Some(21));
        assert_eq!(m.blob_index(2, 4, 1), Some(30));
        assert_eq!(m.blob_index(2, 5, 0), None);
        assert_eq!(m.blob_index(3, 0, 0), None);
        assert!((levels[2].sample_spacing(&m) - 10.0).abs() < 1e-3);
    }

    #[test]
    fn invalid_lod_levels_rejected() {
        use std::io::Cursor;

        for lods in [vec![], vec![1], vec![0, 0], vec![0, 2, 1], vec![0, 16]] {
            let opts = TileOptions {
                stored_side: 16,
                lod_levels: lods.clone(),
                ..Default::default()
            };
            assert!(
                TileWriter::new(Cursor::new(Vec::new()), 32, 32, opts).is_err(),
                "{lods:?} should be rejected"
            );
        }
    }

    #[test]
    fn lod_levels_below_min_tile_rejected() {
        use std::io::Cursor;

        // Level 1 would need a stored tile of 8 px, below MIN_TILE_SIZE.
        let opts = TileOptions {
            stored_side: 16,
            lod_levels: vec![0, 1],
            ..Default::default()
        };
        assert!(TileWriter::new(Cursor::new(Vec::new()), 32, 32, opts).is_err());
    }

    #[test]
    fn lod_levels_swallowed_by_border_rejected() {
        // stored 64, border 16: level 2 -> stored 16 <= border 16, empty core.
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            stored_side: 64,
            border: 16,
            grid_width: 48,
            grid_height: 48,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 0b111,
        };
        assert!(write_metadata(&m).is_err());
    }

    /// Encode every level of a logical grid, using the public `pad` /
    /// `resample` / `extract_tile` helpers.
    fn encode_lod_grid(data: &[u8], width: u32, height: u32, opts: &TileOptions) -> Vec<u8> {
        use std::io::Cursor;

        let mut writer =
            TileWriter::new(Cursor::new(Vec::new()), width, height, opts.clone()).unwrap();
        let meta = *writer.metadata();
        let logical0 = meta.stored_side - meta.border as u32;
        let pad_w = meta.count_x * logical0;
        let pad_h = meta.count_y * logical0;
        let padded = crate::lod::pad(data, width, height, pad_w, pad_h).unwrap();
        for level in meta.levels() {
            let level_data =
                crate::lod::resample(&padded, pad_w, pad_h, level.grid_width, level.grid_height)
                    .unwrap();
            for ty in 0..meta.count_y {
                for tx in 0..meta.count_x {
                    let tile = crate::lod::extract_tile(
                        &level_data,
                        level.grid_width,
                        level.grid_height,
                        tx,
                        ty,
                        opts.stored_side >> level.lod,
                        opts.border,
                    )
                    .unwrap();
                    writer.add_tile_at(level.lod, tx, ty, &tile).unwrap();
                }
            }
        }
        writer.finish().unwrap().into_inner()
    }

    fn check_lod_roundtrip(opts: &TileOptions, tolerance: f32) {
        use std::io::Cursor;

        let (w, h) = (300u32, 200u32);
        let data = make_grid(w, h);
        let table = encode_lod_grid(&data, w, h, opts);
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        let meta = *reader.metadata();
        let lods: Vec<u8> = meta.levels().map(|l| l.lod).collect();
        assert_eq!(lods, opts.lod_levels);

        let logical0 = meta.stored_side - meta.border as u32;
        let pad_w = meta.count_x * logical0;
        let pad_h = meta.count_y * logical0;
        let padded = crate::lod::pad(&data, w, h, pad_w, pad_h).unwrap();
        let left = (meta.border / 2) as i64;
        for level in meta.levels() {
            // Expected level grid: box-resampled from the padded level 0.
            let expected_level =
                crate::lod::resample(&padded, pad_w, pad_h, level.grid_width, level.grid_height)
                    .unwrap();

            let logical = level.logical as i64;
            for ty in 0..meta.count_y {
                for tx in 0..meta.count_x {
                    let tile = reader.read_tile(level.lod, tx, ty).unwrap();
                    assert_eq!((tile.lod, tile.tile_x, tile.tile_y), (level.lod, tx, ty));
                    assert_eq!(tile.stored_side, level.stored_side);
                    assert_eq!(tile.logical_side(), level.logical);
                    let x0 = tx * level.logical;
                    let y0 = ty * level.logical;
                    assert_eq!(tile.valid_x, x0..(x0 + level.logical).min(level.grid_width));
                    assert_eq!(
                        tile.valid_y,
                        y0..(y0 + level.logical).min(level.grid_height)
                    );

                    for sy in 0..tile.stored_side {
                        for sx in 0..tile.stored_side {
                            let gx = tx as i64 * logical + sx as i64 - left;
                            let gy = ty as i64 * logical + sy as i64 - left;
                            let got = local_float(&tile, sx, sy);
                            if gx >= 0
                                && gy >= 0
                                && (gx as u32) < level.grid_width
                                && (gy as u32) < level.grid_height
                            {
                                let expected = level_float(
                                    &expected_level,
                                    level.grid_width,
                                    gx as u32,
                                    gy as u32,
                                );
                                if expected.is_nan() {
                                    assert!(
                                        got.is_nan(),
                                        "lod {} tile ({tx},{ty}) local ({sx},{sy}) should be a hole",
                                        level.lod
                                    );
                                } else {
                                    assert!(
                                        (got - expected).abs() <= tolerance,
                                        "lod {} tile ({tx},{ty}) local ({sx},{sy}): got {got}, expected {expected}",
                                        level.lod
                                    );
                                }
                            } else {
                                assert!(got.is_nan(), "outside the level grid must be NaN");
                            }
                        }
                    }
                }
            }
        }

        let missing = (0..=MAX_LOD)
            .find(|k| !opts.lod_levels.contains(k))
            .unwrap();
        assert!(reader.read_tile(missing, 0, 0).is_err());
    }

    #[test]
    fn lod_raw_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 64,
                compress_qtq: false,
                file_compress: FileCompress::None,
                lod_levels: vec![0, 1, 2],
                ..Default::default()
            },
            0.0,
        );
    }

    #[test]
    fn lod_raw_bordered_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 64,
                border: 4,
                compress_qtq: false,
                file_compress: FileCompress::None,
                lod_levels: vec![0, 1, 2],
                ..Default::default()
            },
            0.0,
        );
    }

    #[test]
    fn lod_qtq_zstd_bordered_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 64,
                border: 2,
                compress_qtq: true,
                file_compress: FileCompress::Zstd,
                accuracy: 0.05,
                lod_levels: vec![0, 1, 2],
                ..Default::default()
            },
            0.05 + 1e-4,
        );
    }

    #[test]
    fn lod_raw_odd_border_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 64,
                border: 3,
                compress_qtq: false,
                file_compress: FileCompress::None,
                lod_levels: vec![0, 1, 2],
                ..Default::default()
            },
            0.0,
        );
    }

    #[test]
    fn lod_qtq_zstd_odd_border_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 64,
                border: 5,
                compress_qtq: true,
                file_compress: FileCompress::Zstd,
                accuracy: 0.05,
                lod_levels: vec![0, 1, 2],
                ..Default::default()
            },
            0.05 + 1e-4,
        );
    }

    #[test]
    fn lod_writer_tile_count_enforced() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 32,
            compress_qtq: false,
            file_compress: FileCompress::None,
            lod_levels: vec![0, 1],
            ..Default::default()
        };
        // 64x64 -> L0 (32px) 2x2 tiles + L1 (16px) 2x2 tiles = 8 tiles.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 64, 64, opts.clone()).unwrap();
        assert_eq!(writer.metadata().all_tile_count(), 8);
        let meta = *writer.metadata();
        let mut order = Vec::new();
        for level in meta.levels() {
            for ty in 0..meta.count_y {
                for tx in 0..meta.count_x {
                    order.push((level.lod, tx, ty));
                    let side = opts.stored_side >> level.lod;
                    writer
                        .add_tile_at(level.lod, tx, ty, &vec![0u8; (side * side * 4) as usize])
                        .unwrap();
                }
            }
        }
        assert_eq!(
            order,
            vec![
                (0, 0, 0),
                (0, 1, 0),
                (0, 0, 1),
                (0, 1, 1),
                (1, 0, 0),
                (1, 1, 0),
                (1, 0, 1),
                (1, 1, 1),
            ]
        );
        assert!(matches!(
            writer.add_tile_at(0, 0, 0, &vec![0u8; 32 * 32 * 4]),
            Err(Error::WriterState(_))
        ));
        assert!(writer.finish().is_ok());

        let mut short = TileWriter::new(Cursor::new(Vec::new()), 64, 64, opts).unwrap();
        let meta = *short.metadata();
        let mut added = 0;
        'fill: for level in meta.levels() {
            for ty in 0..meta.count_y {
                for tx in 0..meta.count_x {
                    if added == 7 {
                        break 'fill;
                    }
                    let side = meta.stored_side >> level.lod;
                    short
                        .add_tile_at(level.lod, tx, ty, &vec![0u8; (side * side * 4) as usize])
                        .unwrap();
                    added += 1;
                }
            }
        }
        assert_eq!(added, 7);
        assert!(short.finish().is_err());
    }

    #[test]
    fn tile_writer_accepts_out_of_order_tiles() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        // 48x48 -> 3x3 = 9 tiles at level 0.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 48, 48, opts).unwrap();
        assert_eq!(writer.metadata().all_tile_count(), 9);

        let mut expected = [0.0f32; 9];
        for idx in (0..9u32).rev() {
            let (tx, ty) = (idx % 3, idx / 3);
            let value = idx as f32 + 1.0;
            let mut data = vec![0u8; 16 * 16 * 4];
            for chunk in data.as_chunks_mut::<4>().0 {
                *chunk = value.to_le_bytes();
            }
            writer.add_tile_at(0, tx, ty, &data).unwrap();
            expected[(ty * 3 + tx) as usize] = value;
        }

        let table = writer.finish().unwrap().into_inner();

        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        for ty in 0..3 {
            for tx in 0..3 {
                let tile = reader.read_tile(0, tx, ty).unwrap();
                let want = expected[(ty * 3 + tx) as usize];
                assert_eq!(local_float(&tile, 0, 0), want);
                assert_eq!(local_float(&tile, 15, 15), want);
            }
        }
    }

    #[test]
    fn tile_writer_rejects_duplicate_tiles() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 32, 32, opts).unwrap();
        let tile = vec![0u8; 16 * 16 * 4];

        writer.add_tile_at(0, 1, 0, &tile).unwrap();
        assert!(matches!(
            writer.add_tile_at(0, 1, 0, &tile),
            Err(Error::WriterState(_))
        ));

        // The writer remains usable after a rejected duplicate.
        writer.add_tile_at(0, 0, 0, &tile).unwrap();
        writer.add_tile_at(0, 0, 1, &tile).unwrap();
        writer.add_tile_at(0, 1, 1, &tile).unwrap();
        assert!(writer.finish().is_ok());
    }

    #[test]
    fn tile_writer_rejects_invalid_tile_coordinates() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 32, 32, opts).unwrap();
        let tile = vec![0u8; 16 * 16 * 4];

        assert!(matches!(
            writer.add_tile_at(0, 2, 0, &tile),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            writer.add_tile_at(1, 0, 0, &tile),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn tile_writer_rejects_wrong_tile_data_length() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 32, 32, opts).unwrap();

        assert!(matches!(
            writer.add_tile_at(0, 0, 0, &[0u8; 4]),
            Err(Error::BadDataLength { .. })
        ));
        assert!(matches!(
            writer.add_tile_f32_at(0, 0, 0, &[0.0; 10]),
            Err(Error::BadDataLength { .. })
        ));
    }

    #[test]
    fn tile_writer_out_of_order_across_lods() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 32,
            compress_qtq: false,
            file_compress: FileCompress::None,
            lod_levels: vec![0, 1],
            ..Default::default()
        };
        // 64x64 -> L0 (32px) 2x2 tiles + L1 (16px) 2x2 tiles = 8 tiles.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 64, 64, opts).unwrap();

        let l0 = vec![0u8; 32 * 32 * 4];
        let l1 = vec![0u8; 16 * 16 * 4];
        // Fill level 1 first, then level 0, both in reverse order.
        for (tx, ty) in [(1, 1), (0, 1), (1, 0), (0, 0)] {
            writer.add_tile_at(1, tx, ty, &l1).unwrap();
        }
        for (tx, ty) in [(1, 1), (0, 1), (1, 0), (0, 0)] {
            writer.add_tile_at(0, tx, ty, &l0).unwrap();
        }

        let table = writer.finish().unwrap().into_inner();
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        for lod in [0u8, 1] {
            for ty in 0..2 {
                for tx in 0..2 {
                    let tile = reader.read_tile(lod, tx, ty).unwrap();
                    assert_eq!((tile.lod, tile.tile_x, tile.tile_y), (lod, tx, ty));
                }
            }
        }
    }

    #[test]
    fn metadata_rejects_bad_counts() {
        let m = Metadata {
            count_x: 5, // 250 / 64 = 3.9 -> ceil is 4
            count_y: 2,
            stored_side: 64,
            border: 0,
            grid_width: 250,
            grid_height: 120,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        assert!(write_metadata(&m).is_err());
    }

    #[test]
    fn raw_roundtrip_exact_with_padding() {
        let (w, h) = (50u32, 30u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, w, h, &opts));
        let meta = read_metadata(&blobs[0]).unwrap();
        assert_eq!((meta.count_x, meta.count_y), (4, 2));
        let tiles = decode_all(&blobs);
        assert_eq!(tiles.len(), 8);

        for tile in &tiles {
            let x0 = tile.tile_x * tile.stored_side;
            let y0 = tile.tile_y * tile.stored_side;
            for ly in 0..tile.stored_side {
                for lx in 0..tile.stored_side {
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
            stored_side: 32,
            border: 0,
            compress_qtq: true,
            file_compress: FileCompress::None,
            accuracy: 0.05,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_levels: vec![0],
            trim_two_plus_one_edge: true,
        };
        let blobs = table_blobs(&encode_grid(&data, w, h, &opts));
        let tiles = decode_all(&blobs);
        for tile in &tiles {
            let x0 = tile.tile_x * tile.stored_side;
            let y0 = tile.tile_y * tile.stored_side;
            for ly in 0..tile.stored_side {
                for lx in 0..tile.stored_side {
                    let gx = x0 + lx;
                    let gy = y0 + ly;
                    let got = local_float(tile, lx, ly);
                    let expected = (gx + gy) as f32 * 0.1;
                    assert!(
                        (got - expected).abs() <= 0.05 + 1e-4,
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
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, w, h, &opts));
        let tiles = decode_all(&blobs);
        for tile in &tiles {
            let x0 = tile.tile_x * tile.stored_side;
            let y0 = tile.tile_y * tile.stored_side;
            for ly in 0..tile.stored_side {
                for lx in 0..tile.stored_side {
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
            stored_side: 16,
            compress_qtq: true,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, w, h, &opts));
        let tiles = decode_all(&blobs);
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
            stored_side: 16,
            border: 0,
            grid_width: 16,
            grid_height: 16,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        let record = {
            let mut r = Vec::new();
            r.extend_from_slice(&0x8000u16.to_le_bytes()); // unknown flag
            r.extend_from_slice(&0u32.to_le_bytes()); // data_size_before
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r
        };
        assert!(decode_tile(&record, &m, 0, 0, 0).is_err());
    }

    #[test]
    fn flatten_requires_qtq() {
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            stored_side: 16,
            border: 0,
            grid_width: 16,
            grid_height: 16,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        let record = {
            let mut r = Vec::new();
            r.extend_from_slice(&FLAG_FLATTEN_OLS.to_le_bytes()); // FLATTEN without QTQ
            r.extend_from_slice(&0u32.to_le_bytes());
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r.extend_from_slice(&0.0f32.to_le_bytes());
            r
        };
        assert!(decode_tile(&record, &m, 0, 0, 0).is_err());
    }

    #[test]
    fn table_roundtrip() {
        use std::io::Cursor;

        let (w, h) = (40u32, 24u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let table = encode_grid(&data, w, h, &opts);
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        assert_eq!(
            (reader.metadata().count_x, reader.metadata().count_y),
            (3, 2)
        );
        let tile = reader.read_tile(0, 2, 1).unwrap();
        assert_eq!((tile.tile_x, tile.tile_y), (2, 1));
        assert_eq!(local_float(&tile, 0, 0), (32 + 16) as f32 * 0.1);
    }

    #[test]
    fn metadata_requires_exact_length() {
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            stored_side: 16,
            border: 0,
            grid_width: 16,
            grid_height: 16,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        let mut bytes = write_metadata(&m).unwrap();
        bytes.push(0);
        assert!(read_metadata(&bytes).is_err());
    }

    #[test]
    fn golden_raw_tile_header() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, 16, 16, &opts));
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
            stored_side: 32,
            border: 0,
            compress_qtq: true,
            file_compress: FileCompress::None,
            accuracy: 0.5,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_levels: vec![0],
            trim_two_plus_one_edge: true,
        };
        let blobs = table_blobs(&encode_grid(&data, w, h, &opts));
        let flags = u16::from_le_bytes([blobs[1][0], blobs[1][1]]);
        assert_ne!(flags & FLAG_FLATTEN_OLS, 0);
        let tiles = decode_all(&blobs);
        for y in 0..h {
            for x in 0..w {
                let got = local_float(&tiles[0], x, y);
                let expected = (x * x + y * y) as f32;
                assert!((got - expected).abs() <= 0.5 + 0.005);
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
            stored_side: 16,
            border: 0,
            compress_qtq: true,
            file_compress: FileCompress::Zstd,
            accuracy: 0.05,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_levels: vec![0],
            trim_two_plus_one_edge: true,
        };
        let blobs = table_blobs(&encode_grid(&data, w, h, &opts));
        let tiles = decode_all(&blobs);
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
            stored_side: 16,
            border: 0,
            compress_qtq: true,
            file_compress: FileCompress::None,
            accuracy: 0.5,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_levels: vec![0],
            trim_two_plus_one_edge: true,
        };
        let blobs = table_blobs(&encode_grid(&data, 16, 16, &opts));
        let mut record = blobs[1].clone();
        let flags = u16::from_le_bytes([record[0], record[1]]);
        assert_ne!(flags & FLAG_FLATTEN_OLS, 0);
        record[TILE_HEADER_SIZE] = 5; // devision 32, invalid for a 16-pixel tile
        let metadata = read_metadata(&blobs[0]).unwrap();
        let err = decode_tile(&record, &metadata, 0, 0, 0).unwrap_err();
        assert!(
            matches!(err, Error::BadFlatten(_)),
            "expected canonical-division validation, got {err:?}"
        );
    }

    #[test]
    fn qtq_trailing_garbage_is_rejected() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: true,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, 16, 16, &opts));
        let mut record = blobs[1].clone();
        record.push(0xAA);
        let new_size = (record.len() - TILE_HEADER_SIZE) as u32;
        record[2..6].copy_from_slice(&new_size.to_le_bytes());
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert!(decode_tile(&record, &metadata, 0, 0, 0).is_err());
    }

    #[test]
    fn zstd_trailing_garbage_is_rejected() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, 16, 16, &opts));
        let mut record = blobs[1].clone();
        record.push(0xAA);
        let metadata = read_metadata(&blobs[0]).unwrap();
        let err = decode_tile(&record, &metadata, 0, 0, 0).unwrap_err();
        assert!(matches!(err, Error::Compression(_)));
    }

    #[test]
    fn declared_size_is_checked_before_zstd_decode() {
        let data = make_grid(16, 16);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let blobs = table_blobs(&encode_grid(&data, 16, 16, &opts));
        let mut record = blobs[1].clone();
        record[2..6].copy_from_slice(&u32::MAX.to_le_bytes());
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert!(decode_tile(&record, &metadata, 0, 0, 0).is_err());
    }

    #[test]
    fn invalid_direct_metadata_and_coordinates_are_rejected() {
        let mut m = Metadata {
            count_x: 1,
            count_y: 1,
            stored_side: 16,
            border: 0,
            grid_width: 16,
            grid_height: 16,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        assert_eq!(m.all_tile_count(), 1);
        assert_eq!(m.blob_index(0, 0, 0), Some(1));
        assert_eq!(m.blob_index(0, 1, 0), None);
        assert!(decode_tile(&[], &m, 0, 1, 0).is_err());
        m.stored_side = 0;
        m.stored_side = 0;
        assert!(decode_tile(&[], &m, 0, 0, 0).is_err());
    }

    #[test]
    fn tile_reader_random_access() {
        use std::io::Cursor;

        let (w, h) = (40u32, 24u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::Zstd,
            ..Default::default()
        };
        let table = encode_grid(&data, w, h, &opts);
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        assert_eq!(reader.metadata().count_x, 3);
        let tile = reader.read_tile(0, 2, 1).unwrap();
        assert_eq!((tile.tile_x, tile.tile_y), (2, 1));
        let tile_at = reader.read_tile_at(0, 0, 0).unwrap();
        assert_eq!((tile_at.tile_x, tile_at.tile_y), (0, 0));
        assert!(reader.read_tile(0, 3, 0).is_err());
    }

    #[test]
    fn tile_reader_checksum_verification_toggle() {
        use std::io::Cursor;

        let (w, h) = (16u32, 16u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let mut bytes = encode_grid(&data, w, h, &opts);

        // Corrupt one byte of the tile body (past the 14-byte clear header). A
        // raw body decodes fine, so only the blob-table CRC32C distinguishes a
        // corrupted payload.
        let payload_offset = {
            let probe = blob_table::Reader::open(Cursor::new(bytes.clone())).unwrap();
            probe.records()[1].offset as usize
        };
        bytes[payload_offset + TILE_HEADER_SIZE] ^= 0xFF;

        // Default open() verifies: the corrupted payload must be rejected.
        let mut verified = TileReader::open(Cursor::new(bytes.clone()), true).unwrap();
        assert!(verified.read_tile(0, 0, 0).is_err());

        // Opt-in verify=false skips the check and decodes the raw body.
        let mut unchecked = TileReader::open(Cursor::new(bytes.clone()), false).unwrap();
        assert!(unchecked.read_tile(0, 0, 0).is_ok());

        // The positional variant honors the same flag.
        let unchecked_at = TileReader::open(Cursor::new(bytes), false).unwrap();
        assert!(unchecked_at.read_tile_at(0, 0, 0).is_ok());
    }

    #[test]
    fn tile_writer_normalizes_edges() {
        use std::io::Cursor;

        let data = make_grid(17, 17);
        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 17, 17, opts).unwrap();

        // Drop the trailing 2^n+1 edge column/row and feed one full 16x16 tile.
        let mut tile_data = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            let src = (y * 17) as usize * 4;
            let dst = (y * 16) as usize * 4;
            tile_data[dst..dst + 16 * 4].copy_from_slice(&data[src..src + 16 * 4]);
        }
        writer.add_tile_at(0, 0, 0, &tile_data).unwrap();
        let table = writer.finish().unwrap().into_inner();

        let blobs = table_blobs(&table);
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert_eq!((metadata.grid_width, metadata.grid_height), (16, 16));
        assert_eq!((metadata.count_x, metadata.count_y), (1, 1));
        let tile = decode_tile(&blobs[1], &metadata, 0, 0, 0).unwrap();
        assert_eq!((tile.stored_side, tile.stored_side), (16, 16));
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(local_float(&tile, x, y), (x + y) as f32 * 0.1);
            }
        }
    }

    #[test]
    fn tile_writer_keeps_edges_when_trim_disabled() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            trim_two_plus_one_edge: false,
            ..Default::default()
        };
        let writer = TileWriter::new(Cursor::new(Vec::new()), 17, 129, opts).unwrap();
        let m = writer.metadata();
        assert_eq!((m.grid_width, m.grid_height), (17, 129));
        assert_eq!((m.count_x, m.count_y), (2, 9));
    }

    #[test]
    fn writer_state_and_argument_errors_are_typed() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            ..Default::default()
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 16, 16, opts).unwrap();
        writer.add_tile_f32_at(0, 0, 0, &[0.0; 256]).unwrap();
        assert!(matches!(
            writer.add_tile_f32_at(0, 0, 0, &[0.0; 256]),
            Err(Error::WriterState(_))
        ));
        let bad = TileOptions {
            accuracy: f32::NAN,
            ..Default::default()
        };
        assert!(matches!(
            TileWriter::new(Cursor::new(Vec::new()), 16, 16, bad),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn oversized_options_and_metadata_are_rejected_before_allocation() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 8192,
            ..Default::default()
        };
        assert!(TileWriter::new(Cursor::new(Vec::new()), 16, 16, opts).is_err());
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            stored_side: 8192,
            border: 0,
            grid_width: 16,
            grid_height: 16,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        assert!(write_metadata(&m).is_err());
        assert!(
            TileWriter::new(
                Cursor::new(Vec::new()),
                u32::MAX,
                u32::MAX,
                TileOptions::default()
            )
            .is_err()
        );
    }

    #[test]
    fn bordered_raw_roundtrip_and_sizes() {
        let (w, h) = (24u32, 12u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 16,
            border: 4,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        assert_eq!(opts.logical_size(), 12);
        let blobs = table_blobs(&encode_bordered_grid(&data, w, h, &opts));
        let meta = read_metadata(&blobs[0]).unwrap();
        assert_eq!(meta.stored_side, 16);
        assert_eq!(meta.border, 4);
        assert_eq!(meta.logical_side(), 12);
        assert_eq!((meta.count_x, meta.count_y), (2, 1));

        let tiles = decode_all(&blobs);
        assert_eq!(tiles.len(), 2);
        for tile in &tiles {
            assert_eq!(tile.stored_side, 16);
            assert_eq!(tile.logical_side(), 12);
            let core = tile.border as u32 / 2;
            for sy in 0..tile.stored_side {
                for sx in 0..tile.stored_side {
                    let gx = (tile.tile_x as i64) * 12 + (sx as i64) - (core as i64);
                    let gy = (tile.tile_y as i64) * 12 + (sy as i64) - (core as i64);
                    let got = local_float(tile, sx, sy);
                    if gx >= 0 && gy >= 0 && (gx as u32) < w && (gy as u32) < h {
                        let expected = (gx as u32 + gy as u32) as f32 * 0.1;
                        assert_eq!(
                            got, expected,
                            "tile ({},{}) local ({sx},{sy})",
                            tile.tile_x, tile.tile_y
                        );
                    } else {
                        assert!(got.is_nan(), "outside-map halo should be NaN");
                    }
                }
            }
        }
        assert_eq!(tiles[0].valid_x, 0..12);
        assert_eq!(tiles[1].valid_x, 12..24);
        assert_eq!(tiles[0].valid_y, 0..12);
        assert_eq!(tiles[1].valid_y, 0..12);
    }

    #[test]
    fn bordered_qtq_zstd_roundtrip() {
        let (w, h) = (24u32, 24u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 16,
            border: 4,
            compress_qtq: true,
            file_compress: FileCompress::Zstd,
            accuracy: 0.05,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_levels: vec![0],
            trim_two_plus_one_edge: true,
        };
        let blobs = table_blobs(&encode_bordered_grid(&data, w, h, &opts));
        let tiles = decode_all(&blobs);
        assert_eq!(tiles.len(), 4);
        for tile in &tiles {
            let core = tile.border as u32 / 2;
            for sy in 0..tile.stored_side {
                for sx in 0..tile.stored_side {
                    let gx = (tile.tile_x as i64) * 12 + (sx as i64) - (core as i64);
                    let gy = (tile.tile_y as i64) * 12 + (sy as i64) - (core as i64);
                    let got = local_float(tile, sx, sy);
                    if gx >= 0 && gy >= 0 && (gx as u32) < w && (gy as u32) < h {
                        let expected = (gx as u32 + gy as u32) as f32 * 0.1;
                        assert!(
                            (got - expected).abs() <= 0.05 + 1e-4,
                            "tile ({},{}) local ({sx},{sy}) got {got} expected {expected}",
                            tile.tile_x,
                            tile.tile_y
                        );
                    } else {
                        assert!(got.is_nan());
                    }
                }
            }
        }
    }

    #[test]
    fn border_validation_rejected() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            border: 16,
            ..Default::default()
        };
        assert!(TileWriter::new(Cursor::new(Vec::new()), 16, 16, opts).is_err());
        let m = Metadata {
            count_x: 1,
            count_y: 1,
            stored_side: 16,
            border: 16,
            grid_width: 16,
            grid_height: 16,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_mask: 1,
        };
        assert!(write_metadata(&m).is_err());
    }

    #[test]
    fn tile_rejects_infinite_heights() {
        use std::io::Cursor;

        let opts = TileOptions {
            stored_side: 16,
            compress_qtq: false,
            file_compress: FileCompress::None,
            ..Default::default()
        };
        let mut tile_data = vec![0u8; 16 * 16 * 4];
        tile_data[0..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 16, 16, opts).unwrap();
        assert!(writer.add_tile_at(0, 0, 0, &tile_data).is_err());
    }
}
