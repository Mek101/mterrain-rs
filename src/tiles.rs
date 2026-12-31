//! Tiled heightmap storage: per-tile records and whole-map encode/decode.
//!
//! Layout:
//! - blob 0: 56-byte metadata ([`Metadata`]), which also describes the
//!   quadtree of LOD levels.
//! - blob 1: node bounds, one `(min, max)` pair per tile (see
//!   [`NodeBounds`]).
//! - blobs 2..N: one tile record each, grouped by LOD level in increasing
//!   `lod` order and row-major within a level. A tile record is a 14-byte
//!   clear header followed by the optionally Zstd-compressed body. A null
//!   tile (no mesh) is a zero-length blob with `(NaN, NaN)` node bounds.
//! - blob N + 1: the rivers record, always present; a zero-length blob when
//!   the table holds no rivers (see [`crate::Rivers`] and
//!   [`TileReader::read_rivers`]).
//!
//! With [`TileOptions::parent_depth`] above zero, a record below the top level
//! may carry the parent-residual flag: some of its QTQ leaves then store
//! corrections to a bilinear prediction from the decoded parent tile, which is
//! needed to decode it. The parent may itself be dependent, up to
//! `parent_depth` records in a row before an independent one.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};
use std::io::{Read, Seek};
use std::ops::Range;

use blob_table::ReadAt;

use crate::bounds::{self, BoundsBuilder, NodeBounds, TileStats};
use crate::compress;
use crate::format::{
    BOUNDS_BLOB, DEFAULT_ZSTD_LEVEL, FLAG_COMPRESSION_QTQ, FLAG_COMPRESSION_ZSTD, FLAG_FLATTEN_OLS,
    FLAG_PARENT_RESIDUAL, FLATTEN_SECTION_HEADER_SIZE, FLATTEN_SECTION_WIDTH, FileCompress,
    MAX_TILE_SIZE, METADATA_BLOB, METADATA_SIZE, MIN_BLOCK_SIZE, MIN_TILE_SIZE, QTQ_HEADER_SIZE,
    TILE_HEADER_SIZE,
};
use crate::heightmap;
use crate::metadata::{self, LevelInfo, Metadata, depth_allows_dependency};
use crate::parent;
use crate::qtq;
use crate::rivers::{self, Rivers};
use crate::{Error, Result};

const KNOWN_TILE_FLAGS: u16 =
    FLAG_FLATTEN_OLS | FLAG_COMPRESSION_QTQ | FLAG_COMPRESSION_ZSTD | FLAG_PARENT_RESIDUAL;

/// Options controlling tiled heightmap encoding.
#[derive(Debug, Clone)]
pub struct TileOptions {
    /// Stored tile width/height in pixels (power of two, >= 16), including
    /// the halo border; the same at every LOD level.
    pub stored_side: u32,
    /// Total halo border in pixels across each axis (even, `>= 2`), the same
    /// at every LOD level. The unique logical core is `stored_side - border`,
    /// with `border / 2` halo pixels on each side.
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
    /// Sea-level height in world units, stored in the metadata.
    pub height_offset: f32,
    /// Number of LOD levels to store (levels `0..n`, contiguous, as CDLOD
    /// needs every level). `None` stores the full quadtree, down to the level
    /// where a single tile covers the map (capped at `MAX_LOD + 1` levels).
    /// `Some(n)` must be in `1..=` that depth.
    pub lod_count: Option<u8>,
    /// Longest chain of tiles that depend on their parent: 0 turns the feature
    /// off, `u8::MAX` lets every level below the top depend.
    ///
    /// Above zero, [`TileEncoder::encode_child_f32`] may store a tile as
    /// corrections to a prediction from its parent. Such a tile is smaller but
    /// cannot be decoded without its parent. Level `k` may do so when
    /// `k % (parent_depth + 1) != parent_depth`, so level 0 always may:
    /// 1 gives levels 0, 2, 4, ...; 2 gives 0, 1, 3, 4, ...
    /// Decoding a tile then reads at most `parent_depth` ancestors.
    /// Requires `compress_qtq`, a non-zero `accuracy` and at least two levels
    /// to have any effect. At 0 the output is the same as without the feature.
    pub parent_depth: u8,
    /// A dependent record is kept only if it is more than this many bytes
    /// smaller than the independent one (see
    /// [`TileOptions::parent_depth`]).
    pub parent_min_savings: usize,
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            stored_side: 64,
            border: 2,
            accuracy: 0.02,
            compress_qtq: true,
            file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            lod_count: None,
            parent_depth: 0,
            parent_min_savings: 0,
        }
    }
}

impl TileOptions {
    /// Logical tile size: the unique (non-halo) core of each tile.
    pub fn logical_size(&self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// Whether a tile of level `lod` may be stored against its parent (see
    /// [`TileOptions::parent_depth`]).
    fn may_depend(&self, lod: u8) -> bool {
        depth_allows_dependency(self.parent_depth, lod)
    }

    /// Resolve `lod_count` against the level-0 tile counts.
    fn resolve_lod_count(&self, count_x: u32, count_y: u32) -> Result<u8> {
        let max = Metadata::max_lod_count(count_x, count_y);
        match self.lod_count {
            None => Ok(max),
            Some(n) if (1..=max).contains(&n) => Ok(n),
            Some(n) => Err(Error::InvalidArgument(format!(
                "lod_count {n} must be in 1..={max} for {count_x}x{count_y} level-0 tiles"
            ))),
        }
    }
}

/// A decoded tile: the full stored grid plus the valid (cropped) extents.
#[derive(Debug, Clone)]
pub struct DecodedTile {
    /// LOD level of this tile (0 = full resolution).
    pub lod: u8,
    pub tile_x: u32,
    pub tile_y: u32,
    /// Stored tile side length in pixels (includes the halo border); the
    /// same at every level.
    pub stored_side: u32,
    /// Total halo border in pixels across each axis (constant across LOD levels).
    pub border: u8,
    /// Core columns of this tile that carry map data, as level vertex
    /// indices (`tile_x * logical ..`, cropped to the level's `grid_width`).
    pub valid_x: Range<u32>,
    /// Core rows of this tile that carry map data (see `valid_x`).
    pub valid_y: Range<u32>,
    pub min_height: f32,
    pub max_height: f32,
    /// Full stored tile as `stored_side * stored_side * 4` little-endian
    /// f32 bytes; empty for a null tile.
    pub pixels: Vec<u8>,
}

impl DecodedTile {
    /// Logical tile side size: the unique (non-halo) core of this tile.
    pub fn logical_side(&self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// If this is a null tile.
    pub fn is_null(&self) -> bool {
        self.pixels.is_empty()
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

/// How a tile's body is encoded, before the optional Zstd pass (see
/// [`TileInspect::compressed`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileEncoding {
    /// A null tile (no mesh): a zero-length record.
    Null,
    /// Raw f32 samples.
    Raw,
    /// QTQ quadtree quantization.
    Qtq,
    /// QTQ quadtree quantization after FLATTEN plane removal.
    QtqFlatten,
}

/// What the table holds for one tile, read from its record header without
/// decoding the body.
#[derive(Debug, Clone, Copy)]
pub struct TileInspect {
    /// LOD level of this tile (0 = full resolution).
    pub lod: u8,
    pub tile_x: u32,
    pub tile_y: u32,
    /// Encoding of the body.
    pub encoding: TileEncoding,
    /// Whether the body is Zstd-compressed.
    pub compressed: bool,
    /// The tile of level `lod + 1` whose decoded samples are needed to decode
    /// this one, or `None` if it decodes on its own (see
    /// [`TileOptions::parent_depth`]). Pass that tile to
    /// [`TileReader::read_tile_with_parent`] or [`decode_tile_with_parent`].
    /// It may itself depend on its parent.
    pub parent_dependency: Option<(u32, u32)>,
    /// Size of the record in the table, clear header included.
    pub stored_bytes: u64,
    /// Declared body size once decompressed, still in its `encoding`, header
    /// excluded.
    pub uncompressed_bytes: u64,
    /// Size of the decoded pixel buffer ([`DecodedTile::pixels`]).
    pub expanded_bytes: u64,
    /// Lowest height recorded in the tile header; `NaN` for a null or
    /// all-holes tile.
    pub min_height: f32,
    /// Highest height recorded in the tile header (see `min_height`).
    pub max_height: f32,
}

/// The clear header at the start of a non-null tile record.
struct TileHeader {
    flags: u16,
    /// Body size before Zstd compression.
    data_size_before: usize,
    min_height: f32,
    max_height: f32,
}

impl TileHeader {
    /// Parse and validate the header at the start of `record`.
    fn parse(record: &[u8], stored_side: u32) -> Result<Self> {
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

        let (min_body, max_body) = tile_body_bounds(stored_side, flags)?;
        if data_size_before < min_body || data_size_before > max_body {
            return Err(Error::BadDataLength {
                expected: max_body,
                got: data_size_before,
            });
        }

        Ok(Self {
            flags,
            data_size_before,
            min_height,
            max_height,
        })
    }
}

/// Describe a record of `length` bytes from its first
/// `min(length, TILE_HEADER_SIZE)` bytes.
fn inspect_tile_from_prefix(
    prefix: &[u8],
    length: usize,
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
) -> Result<TileInspect> {
    if length == 0 {
        return Ok(TileInspect {
            lod,
            tile_x,
            tile_y,
            encoding: TileEncoding::Null,
            compressed: false,
            parent_dependency: None,
            stored_bytes: 0,
            uncompressed_bytes: 0,
            expanded_bytes: 0,
            min_height: f32::NAN,
            max_height: f32::NAN,
        });
    }

    let stored_side = metadata.stored_side;
    let header = TileHeader::parse(prefix, stored_side)?;
    let compressed = header.flags & FLAG_COMPRESSION_ZSTD != 0;
    let body_len = length - TILE_HEADER_SIZE;
    if !compressed && body_len != header.data_size_before {
        return Err(Error::BadDataLength {
            expected: header.data_size_before,
            got: body_len,
        });
    }
    let encoding = if header.flags & FLAG_FLATTEN_OLS != 0 {
        TileEncoding::QtqFlatten
    } else if header.flags & FLAG_COMPRESSION_QTQ != 0 {
        TileEncoding::Qtq
    } else {
        TileEncoding::Raw
    };

    Ok(TileInspect {
        lod,
        tile_x,
        tile_y,
        encoding,
        compressed,
        parent_dependency: needed_parent(metadata, prefix, lod, tile_x, tile_y),
        stored_bytes: length as u64,
        uncompressed_bytes: header.data_size_before as u64,
        expanded_bytes: u64::from(stored_side) * u64::from(stored_side) * 4,
        min_height: header.min_height,
        max_height: header.max_height,
    })
}

/// A blob-table reader that fetches only the requested tile payloads.
#[derive(Debug)]
pub struct TileReader<R> {
    reader: blob_table::Reader<R>,
    metadata: Metadata,
    bounds: NodeBounds,
    /// Whether `read_tile` / `read_tile_at` verify each tile payload's
    /// blob-table CRC32C. Metadata and bounds are always verified.
    verify: bool,
}

/// Encodes tiles independently of any table, through `&self`.
///
/// Obtain one from [`TileWriter::encoder`] and share
/// it between threads; feed the results to
/// [`TileWriter::add_encoded_tile_at`] in any order.
///
/// An encoder owns a Zstd context that it reuses for every tile, so create one
/// per worker thread, keep it for that thread's tiles, and drop it when done
/// to free the context.
pub struct TileEncoder {
    options: TileOptions,
    zstd: Option<zstd::bulk::Compressor<'static>>,
}

impl std::fmt::Debug for TileEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileEncoder")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl TileEncoder {
    fn check_length(&self, data: &[f32]) -> Result<()> {
        let stored_side = self.options.stored_side;
        let expected = (stored_side as usize) * (stored_side as usize);
        if data.len() != expected {
            return Err(Error::BadDataLength {
                expected,
                got: data.len(),
            });
        }
        Ok(())
    }

    /// Encode one full tile of `stored_side * stored_side` heights (NaN =
    /// hole).
    fn encode(&mut self, data: &[f32]) -> Result<EncodedTile> {
        self.check_length(data)?;
        let stored_side = self.options.stored_side;
        let (record, min, max) =
            encode_tile_floats(data, &self.options, stored_side, self.zstd.as_mut(), None)?;

        Ok(EncodedTile {
            record,
            min,
            max,
            stats: TileStats::compute(data, stored_side as usize, self.options.border),
            stored_side,
            border: self.options.border,
            dependency: None,
            prediction: None,
        })
    }

    /// [`TileEncoder::encode`] for `stored_side * stored_side * 4` bytes of
    /// little-endian f32.
    pub fn encode_bytes(&mut self, data: &[u8]) -> Result<EncodedTile> {
        self.encode(&heightmap::from_le_bytes(data)?)
    }

    /// [`TileEncoder::encode`] for `stored_side * stored_side * 4` bytes of
    /// little-endian f32.
    pub fn encode_f32(&mut self, data: &[f32]) -> Result<EncodedTile> {
        self.encode(data)
    }

    /// Decode an encoded tile, to encode its four children against.
    /// Children are predicted from exactly what the table will hold, so add
    /// the same `parent` tile to the writer afterwards (or before).
    pub fn decode_parent(&self, parent: &EncodedTile) -> Result<ParentTile> {
        if parent.stored_side != self.options.stored_side || parent.border != self.options.border {
            return Err(Error::InvalidArgument(
                "parent tile was produced with different tile options".into(),
            ));
        }

        let header = TileHeader::parse(&parent.record, parent.stored_side)?;
        Ok(ParentTile {
            pixels: decode_record_floats(
                &parent.record,
                &header,
                parent.stored_side,
                parent.prediction.as_deref(),
            )?,
            hash: record_hash(&parent.record),
            stored_side: parent.stored_side,
            border: parent.border,
        })
    }

    /// Encode tile `(tile_x, tile_y)` of level `lod`, which may be stored as
    /// corrections to `parent`, the tile `(tile_x / 2, tile_y / 2)` of level
    /// `lod + 1`. Encode a table's levels from the coarsest down.
    ///
    /// The dependent form is used only on the levels allowed by
    /// [`TileOptions::parent_depth`] and when it saves more than
    /// [`TileOptions::parent_min_savings`] bytes; otherwise this is
    /// [`TileEncoder::encode_f32`]. A dependent tile can only be added at
    /// these coordinates.
    pub fn encode_child_f32(
        &mut self,
        data: &[f32],
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        parent: &ParentTile,
    ) -> Result<EncodedTile> {
        if parent.stored_side != self.options.stored_side || parent.border != self.options.border {
            return Err(Error::InvalidArgument(
                "parent tile was decoded with different tile options".into(),
            ));
        }
        let independent = self.encode(data)?;
        if !self.options.may_depend(lod) {
            return Ok(independent);
        }

        let side = self.options.stored_side;
        let prediction = parent::predict(
            &parent.pixels,
            side as usize,
            self.options.border,
            tile_x,
            tile_y,
        );

        let (record, ..) = encode_tile_floats(
            data,
            &self.options,
            side,
            self.zstd.as_mut(),
            Some(&prediction),
        )?;

        let header = TileHeader::parse(&record, side)?;
        let smaller =
            record.len().saturating_add(self.options.parent_min_savings) < independent.record.len();
        if header.flags & FLAG_PARENT_RESIDUAL == 0 || !smaller {
            return Ok(independent);
        }

        Ok(EncodedTile {
            record,
            prediction: Some(prediction),
            dependency: Some(Dependency {
                lod,
                tile_x,
                tile_y,
                parent_hash: parent.hash,
            }),
            ..independent
        })
    }

    /// [`TileEncoder::encode_child_f32`] for `stored_side * stored_side * 4`
    /// bytes of little-endian f32.
    pub fn encode_child_bytes(
        &mut self,
        data: &[u8],
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        parent: &ParentTile,
    ) -> Result<EncodedTile> {
        let data = heightmap::from_le_bytes(data)?;
        self.encode_child_f32(&data, lod, tile_x, tile_y, parent)
    }
}

/// A decoded tile that its children can be encoded against; see
/// [`TileEncoder::decode_parent`].
#[derive(Debug, Clone)]
pub struct ParentTile {
    pixels: Vec<f32>,
    /// Hash of the record it was decoded from.
    hash: u64,
    stored_side: u32,
    border: u8,
}

/// What a dependent record was encoded for and against.
#[derive(Debug, Clone, Copy)]
struct Dependency {
    lod: u8,
    tile_x: u32,
    tile_y: u32,
    parent_hash: u64,
}

fn record_hash(record: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(record);
    hasher.finish()
}

/// A tile encoded by a [`TileEncoder`], ready for
/// [`TileWriter::add_encoded_tile_at`].
#[derive(Debug, Clone)]
pub struct EncodedTile {
    record: Vec<u8>,
    min: f32,
    max: f32,
    stats: TileStats,
    stored_side: u32,
    border: u8,
    dependency: Option<Dependency>,
    /// What a dependent record was encoded with, needed to decode it again.
    prediction: Option<Vec<f32>>,
}

impl EncodedTile {
    /// Size of the encoded tile record in bytes.
    pub fn len(&self) -> usize {
        self.record.len()
    }

    pub fn is_empty(&self) -> bool {
        self.record.is_empty()
    }
}

/// Streaming tiled writer.
///
/// The table's levels form a CDLOD-style quadtree: every level stores tiles
/// of the same `stored_side` and `border`, level `k` has
/// `ceil(count / 2^k)` tiles per axis, and its samples sit on the level-0
/// vertex lattice of spacing `2^k` (see [`Metadata`]). Produce level tiles
/// with [`crate::TileGeometry`].
///
/// Feed exactly `metadata().all_tile_count()` full tiles, each added by
/// coordinates with `add_tile_at` / `add_tile_f32_at` / `add_null_tile_at`
/// in any order and exactly once, then call `finish`, which also writes the
/// node bounds.
///
/// Adding a duplicate tile or calling `finish` early returns
/// [`Error::WriterState`].
pub struct TileWriter<W: std::io::Write + Seek> {
    writer: blob_table::Writer<W>,
    options: TileOptions,
    metadata: Metadata,
    bounds: BoundsBuilder,
    total: u32,
    /// Running level-0 height range over the added tiles (NaN-aware).
    height_min: f32,
    height_max: f32,
    /// With `parent_depth`, the hash of each record above level 0, by blob.
    parent_hashes: HashMap<usize, u64>,
    /// `(parent blob, hash it must have)` of each dependent tile.
    dependencies: Vec<(usize, u64)>,
}

impl<W: std::io::Write + Seek> TileWriter<W> {
    /// Writes the metadata blob and returns a writer that must be fed exactly
    /// `metadata().all_tile_count()` full tiles: every tile of each of the
    /// `metadata().lod_count` levels, each one exactly once.
    ///
    /// The table always ends with a rivers record: an empty one unless
    /// [`TileWriter::add_rivers`] stores a set.
    pub fn new(dst: W, width: u32, height: u32, options: TileOptions) -> Result<Self> {
        validate_options(&options)?;
        if width == 0 || height == 0 {
            return Err(Error::BadDimensions { width, height });
        }

        let logical = options.logical_size();
        let count_x = metadata::level0_tile_count(width, logical);
        let count_y = metadata::level0_tile_count(height, logical);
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
            min_height: f32::NAN,
            max_height: f32::NAN,
            lod_count: options.resolve_lod_count(count_x, count_y)?,
            // Lossless and raw tables never hold a dependent tile.
            parent_depth: if options.compress_qtq && options.accuracy > 0.0 {
                options.parent_depth
            } else {
                0
            },
        };
        metadata::validate(&metadata)?;

        let tile_count = metadata.all_tile_count();
        let total = u32::try_from(tile_count)
            .map_err(|_| Error::InvalidArgument("too many tiles".into()))?;
        let record_count = u32::try_from(metadata.record_count())
            .map_err(|_| Error::InvalidArgument("too many table records".into()))?;
        // The metadata blob is written in `finish`, once the whole-map height
        // range is known.
        let writer = blob_table::Writer::new(dst, record_count).map_err(table_err)?;

        let accuracy = options.compress_qtq.then_some(options.accuracy);
        Ok(Self {
            writer,
            options,
            metadata,
            bounds: BoundsBuilder::new(metadata, accuracy),
            total,
            height_min: f32::NAN,
            height_max: f32::NAN,
            parent_hashes: HashMap::new(),
            dependencies: Vec::new(),
        })
    }

    /// Metadata written to blob 0, including the per-level geometry.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// A new [`TileEncoder`] with this writer's options and its own Zstd
    /// context. Create one per encoding thread and hand its tiles to
    /// [`TileWriter::add_tile_at`].
    pub fn encoder(&self) -> Result<TileEncoder> {
        let zstd = match self.options.file_compress.zstd_level() {
            Some(level) => Some(compress::new_zstd_compressor(level)?),
            None => None,
        };
        Ok(TileEncoder {
            options: self.options.clone(),
            zstd,
        })
    }

    /// Store a tile already encoded by this writer's [`TileEncoder`] (see
    /// [`TileWriter::encoder`]) at `(lod, tile_x, tile_y)`.
    /// It is suitable as the serial stage of a parallel pipeline.
    pub fn add_tile_at(
        &mut self,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        tile: EncodedTile,
    ) -> Result<()> {
        let blob = self.get_writable_blob(lod, tile_x, tile_y)?;
        if tile.stored_side != self.options.stored_side || tile.border != self.options.border {
            return Err(Error::InvalidArgument(
                "encoded tile was produced with different tile options".into(),
            ));
        }

        let dependency = tile
            .dependency
            .map(|d| self.parent_blob(lod, tile_x, tile_y, d))
            .transpose()?;

        self.writer
            .add_blob_at(blob, &tile.record)
            .map_err(table_err)?;
        self.bounds.record(lod, tile_x, tile_y, &tile.stats);
        self.dependencies.extend(dependency);
        if self.options.parent_depth > 0 && lod > 0 {
            self.parent_hashes.insert(blob, record_hash(&tile.record));
        }
        // The global height range describes the level-0 map; coarser levels
        // are filtered from it and lie within its extremes.
        if lod == 0 {
            self.height_min = self.height_min.min(tile.min);
            self.height_max = self.height_max.max(tile.max);
        }

        Ok(())
    }

    /// Check that a dependent tile may go at `(lod, tile_x, tile_y)`, and
    /// return its parent's blob with the hash that record must have.
    fn parent_blob(
        &self,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        dependency: Dependency,
    ) -> Result<(usize, u64)> {
        if !self.metadata.may_depend_on_parent(lod) {
            return Err(Error::InvalidArgument(format!(
                "this table does not allow a dependent tile at LOD level {lod}"
            )));
        }

        if (lod, tile_x, tile_y) != (dependency.lod, dependency.tile_x, dependency.tile_y) {
            return Err(Error::InvalidArgument(format!(
                "tile was encoded as tile ({}, {}) of LOD level {} and cannot be stored elsewhere",
                dependency.tile_x, dependency.tile_y, dependency.lod
            )));
        }

        let (px, py) = self.metadata.parent(lod, tile_x, tile_y).ok_or_else(|| {
            Error::InvalidArgument("a dependent tile needs a table with a parent level".into())
        })?;

        Ok((self.tile_blob(lod + 1, px, py)?, dependency.parent_hash))
    }

    /// Store a null tile at `(lod, tile_x, tile_y)` as a
    /// zero-length blob (no header, no body), recorded as `(NaN, NaN)` node
    /// bounds.
    ///
    /// A null tile stands for a region with no mesh; its descendants should
    /// also be null so the conservative node bounds stay `(NaN, NaN)`.
    pub fn add_null_tile_at(&mut self, lod: u8, tile_x: u32, tile_y: u32) -> Result<()> {
        let blob = self.get_writable_blob(lod, tile_x, tile_y)?;

        self.writer.add_blob_at(blob, &[]).map_err(table_err)?;
        self.bounds.record_null(lod, tile_x, tile_y);
        Ok(())
    }

    /// Store `rivers` in the trailing rivers record. At most once per table,
    /// before [`TileWriter::finish`]; a table that never calls this stores an
    /// empty rivers record.
    ///
    /// Every point must lie inside the map: `0 <= x <= grid_width`,
    /// `0 <= y <= grid_height` in level-0 sample coordinates.
    pub fn add_rivers(&mut self, rivers: &Rivers) -> Result<()> {
        let blob = self.metadata.rivers_blob();
        if self.writer.has_blob_at(blob) {
            return Err(Error::WriterState(
                "rivers have already been written".into(),
            ));
        }
        rivers.validate()?;
        let (max_x, max_y) = (
            self.metadata.grid_width as f32,
            self.metadata.grid_height as f32,
        );
        for (r, river) in rivers.rivers.iter().enumerate() {
            for (i, p) in river.points.iter().enumerate() {
                if !(0.0..=max_x).contains(&p.x) || !(0.0..=max_y).contains(&p.y) {
                    return Err(Error::BadRivers(format!(
                        "river {r} point {i} ({}, {}) is outside the {}x{} grid",
                        p.x, p.y, self.metadata.grid_width, self.metadata.grid_height
                    )));
                }
            }
        }
        let record = rivers::encode_rivers(rivers, self.options.file_compress)?;
        self.writer.add_blob_at(blob, &record).map_err(table_err)?;
        Ok(())
    }

    /// Resolve a tile's blob-table slot and reject a tile already written.
    fn get_writable_blob(&self, lod: u8, tile_x: u32, tile_y: u32) -> Result<usize> {
        let blob = self.tile_blob(lod, tile_x, tile_y)?;
        if self.writer.has_blob_at(blob) {
            return Err(Error::WriterState(format!(
                "tile ({tile_x}, {tile_y}) of LOD level {lod} has already been written"
            )));
        }

        Ok(blob)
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

    /// Write the node bounds, finalize the table index and return the sink.
    pub fn finish(mut self) -> Result<W> {
        // A table without rivers still stores an empty rivers record.
        let rivers_blob = self.metadata.rivers_blob();
        if !self.writer.has_blob_at(rivers_blob) {
            self.writer
                .add_blob_at(rivers_blob, &[])
                .map_err(table_err)?;
        }
        // Tiles and the rivers record are in; the metadata and bounds slots
        // are still empty.
        let written = self.writer.written();
        if written != self.total + 1 {
            return Err(Error::WriterState(format!(
                "finish called after {} of {} tiles",
                written - 1,
                self.total
            )));
        }

        if self
            .dependencies
            .iter()
            .any(|(blob, hash)| self.parent_hashes.get(blob) != Some(hash))
        {
            return Err(Error::WriterState(
                "a dependent tile was encoded against a different parent than the one stored"
                    .into(),
            ));
        }

        let (min, max) = match self.options.compress_qtq.then_some(self.options.accuracy) {
            Some(accuracy) => bounds::widen_bounds(self.height_min, self.height_max, accuracy),
            None => (self.height_min, self.height_max),
        };
        self.metadata.min_height = min;
        self.metadata.max_height = max;

        self.writer
            .add_blob_at(METADATA_BLOB, &metadata::write_metadata(&self.metadata)?)
            .map_err(table_err)?;
        self.writer
            .add_blob_at(BOUNDS_BLOB, &self.bounds.finish())
            .map_err(table_err)?;
        self.writer.finish().map_err(table_err)
    }
}

/// Decode one tile record using the shared metadata, its level and its
/// coordinates within that level.
///
/// Fails on a record that depends on its parent (see
/// [`TileInspect::parent_dependency`]); use [`decode_tile_with_parent`].
pub fn decode_tile(
    record: &[u8],
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
) -> Result<DecodedTile> {
    decode_record(record, metadata, lod, tile_x, tile_y, None)
}

/// [`decode_tile`] with the decoded parent tile, `(tile_x / 2, tile_y / 2)` of
/// level `lod + 1`, from the same table. `parent` is ignored by a record that
/// does not depend on it.
pub fn decode_tile_with_parent(
    record: &[u8],
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
    parent: &DecodedTile,
) -> Result<DecodedTile> {
    decode_record(record, metadata, lod, tile_x, tile_y, Some(parent))
}

/// The prediction a dependent record at `(lod, tile_x, tile_y)` is decoded
/// with.
fn parent_prediction(
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
    parent: Option<&DecodedTile>,
) -> Result<Vec<f32>> {
    let coordinates = metadata
        .parent(lod, tile_x, tile_y)
        .filter(|_| metadata.may_depend_on_parent(lod))
        .ok_or_else(|| {
            Error::BadFlags(format!(
                "a tile of LOD level {lod} cannot depend on a parent"
            ))
        })?;
    let parent = parent.ok_or_else(|| {
        Error::InvalidArgument("this tile needs its parent tile to be decoded".into())
    })?;
    let pixels = parent.to_f32_vec();
    let side = metadata.stored_side as usize;
    if coordinates != (parent.tile_x, parent.tile_y)
        || parent.lod != lod + 1
        || parent.stored_side != metadata.stored_side
        || parent.border != metadata.border
        || pixels.len() != side * side
    {
        return Err(Error::InvalidArgument("not the parent of this tile".into()));
    }
    Ok(parent::predict(
        &pixels,
        side,
        metadata.border,
        tile_x,
        tile_y,
    ))
}

/// Inflate and decode the body of a non-null record.
fn decode_record_floats(
    record: &[u8],
    header: &TileHeader,
    width: u32,
    prediction: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let body = record_body(record, header)?;
    heightmap::decode_body(&body, width, header.flags, prediction)
}

/// The body of a non-null record, after Zstd decompression.
fn record_body<'a>(record: &'a [u8], header: &TileHeader) -> Result<Cow<'a, [u8]>> {
    let body = &record[TILE_HEADER_SIZE..];
    let expected = header.data_size_before;
    let body = if header.flags & FLAG_COMPRESSION_ZSTD != 0 {
        Cow::Owned(compress::decompress_limited(
            body,
            FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
            expected,
        )?)
    } else {
        Cow::Borrowed(body)
    };
    if body.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: body.len(),
        });
    }
    Ok(body)
}

fn decode_record(
    record: &[u8],
    metadata: &Metadata,
    lod: u8,
    tile_x: u32,
    tile_y: u32,
    parent: Option<&DecodedTile>,
) -> Result<DecodedTile> {
    metadata::validate(metadata)?;

    let level = locate_tile(metadata, lod, tile_x, tile_y)?.0;

    let width = metadata.stored_side;
    let logical = width - metadata.border as u32;
    let x0 = (tile_x as u64) * (logical as u64);
    let y0 = (tile_y as u64) * (logical as u64);
    let x1 = ((tile_x as u64 + 1) * (logical as u64)).min(level.grid_width as u64);
    let y1 = ((tile_y as u64 + 1) * (logical as u64)).min(level.grid_height as u64);
    let valid_x = (x0 as u32)..(x1 as u32);
    let valid_y = (y0 as u32)..(y1 as u32);

    // A zero-length blob is a null (fully-underwater) tile: no header, no
    // body.
    if record.is_empty() {
        return Ok(DecodedTile {
            lod,
            tile_x,
            tile_y,
            stored_side: width,
            border: metadata.border,
            valid_x,
            valid_y,
            min_height: f32::NAN,
            max_height: f32::NAN,
            pixels: Vec::new(),
        });
    }

    let header = TileHeader::parse(record, width)?;
    let prediction = (header.flags & FLAG_PARENT_RESIDUAL != 0)
        .then(|| parent_prediction(metadata, lod, tile_x, tile_y, parent))
        .transpose()?;

    let pixels = if header.flags & FLAG_COMPRESSION_QTQ != 0 {
        heightmap::to_le_bytes(&decode_record_floats(
            record,
            &header,
            width,
            prediction.as_deref(),
        )?)
    } else {
        // Raw f32 body: already in output form (length bounded above).
        record_body(record, &header)?.into_owned()
    };
    let TileHeader {
        min_height,
        max_height,
        ..
    } = header;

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
    let level = locate_level(metadata, lod)?;
    let index = metadata
        .blob_index(lod, tile_x, tile_y)
        .ok_or_else(|| Error::InvalidArgument("tile coordinates out of range".into()))?;

    Ok((level, index))
}

/// Resolve a level, rejecting one that is not stored.
fn locate_level(metadata: &Metadata, lod: u8) -> Result<LevelInfo> {
    metadata
        .level(lod)
        .ok_or_else(|| Error::InvalidArgument(format!("LOD level {lod} is not stored")))
}

fn validate_options(options: &TileOptions) -> Result<()> {
    let tile = options.stored_side;
    if !(MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&tile) || !tile.is_power_of_two() {
        return Err(Error::InvalidArgument(format!(
            "stored tile size {tile} must be a power of two in {MIN_TILE_SIZE}..={MAX_TILE_SIZE}"
        )));
    }

    metadata::check_border(options.border, tile).map_err(Error::InvalidArgument)?;

    qtq::validate_accuracy(options.accuracy)?;
    if let Some(level) = options.file_compress.zstd_level() {
        compress::validate_zstd_level(level)?;
    }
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
    if flags & FLAG_PARENT_RESIDUAL != 0 && flags & FLAG_COMPRESSION_QTQ == 0 {
        return Err(Error::BadFlags("parent residuals require QTQ".into()));
    }
    if flags & FLAG_PARENT_RESIDUAL != 0 && flags & FLAG_FLATTEN_OLS != 0 {
        return Err(Error::BadFlags("parent residuals exclude FLATTEN".into()));
    }
    Ok(())
}

fn encode_tile_floats(
    floats: &[f32],
    options: &TileOptions,
    tile: u32,
    zstd: Option<&mut zstd::bulk::Compressor<'static>>,
    prediction: Option<&[f32]>,
) -> Result<(Vec<u8>, f32, f32)> {
    let encoded = heightmap::encode_body_with_parent(
        floats,
        tile,
        options.accuracy,
        options.compress_qtq,
        prediction,
    )?;
    let mut flags = encoded.flags;
    let mut body = encoded.body;

    // Tiles are at most MAX_TILE_SIZE^2 * 4 = 64 MiB, so this always fits.
    let data_size_before = u32::try_from(body.len())
        .map_err(|_| Error::Unsupported("tile body larger than u32".into()))?;
    if let Some(compressor) = zstd {
        body = compressor.compress(&body)?;
        flags |= FLAG_COMPRESSION_ZSTD;
    }

    let mut record = Vec::with_capacity(TILE_HEADER_SIZE + body.len());
    record.extend_from_slice(&flags.to_le_bytes());
    record.extend_from_slice(&data_size_before.to_le_bytes());
    record.extend_from_slice(&encoded.min.to_le_bytes());
    record.extend_from_slice(&encoded.max.to_le_bytes());
    record.extend_from_slice(&body);
    Ok((record, encoded.min, encoded.max))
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
    /// Open a table and read its metadata and node-bounds blobs. Tile
    /// payloads remain unread.
    ///
    /// Blobs 0 (metadata) and 1 (bounds) are always verified. When `verify`
    /// is false, tile payload checksums are skipped; tile records carry no
    /// checksum of their own, so corruption of tile payloads goes undetected
    /// in that mode.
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

        let metadata_bytes = reader.read_blob(METADATA_BLOB, true).map_err(table_err)?;
        let metadata = metadata::read_metadata(&metadata_bytes)?;
        let expected = metadata.record_count();
        if reader.len() != expected {
            return Err(Error::BadMetadata(format!(
                "expected {expected} table records, got {}",
                reader.len()
            )));
        }

        let bounds_len = reader.records()[BOUNDS_BLOB].length as usize;
        if bounds_len != metadata.bounds_blob_len() {
            return Err(Error::BadMetadata(format!(
                "bounds blob length {bounds_len}, expected {}",
                metadata.bounds_blob_len()
            )));
        }
        let bounds_bytes = reader.read_blob(BOUNDS_BLOB, true).map_err(table_err)?;
        let bounds = bounds::decode_bounds(&bounds_bytes, &metadata)?;

        Ok(Self {
            reader,
            metadata,
            bounds,
            verify,
        })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Conservative `(min, max)` height of every node, for CDLOD selection
    /// and culling without reading tile payloads.
    pub fn bounds(&self) -> &NodeBounds {
        &self.bounds
    }

    /// Read and decode tile `(tile_x, tile_y)` of level `lod`.
    ///
    /// A tile that depends on its parent also reads and decodes its ancestors,
    /// every time. To reuse decoded tiles, ask [`TileReader::inspect_tile`]
    /// which parent is needed and call [`TileReader::read_tile_with_parent`].
    /// [`Metadata::may_depend_on_parent`] says which levels are concerned.
    pub fn read_tile(&mut self, lod: u8, tile_x: u32, tile_y: u32) -> Result<DecodedTile> {
        let record = self.read_record(lod, tile_x, tile_y)?;

        match needed_parent(&self.metadata, &record, lod, tile_x, tile_y) {
            Some((px, py)) => {
                // Each step goes one level up, so the recursion ends.
                let parent = self.read_tile(lod + 1, px, py)?;
                decode_tile_with_parent(&record, &self.metadata, lod, tile_x, tile_y, &parent)
            }
            None => decode_tile(&record, &self.metadata, lod, tile_x, tile_y),
        }
    }

    /// Read tile `(tile_x, tile_y)` of level `lod` and decode it with an
    /// already decoded `parent`, without reading any other tile payload.
    ///
    /// `parent` must be the tile [`TileInspect::parent_dependency`] names, at
    /// level `lod + 1` of this table: a tile with other coordinates or another
    /// geometry is rejected, but one from a different table cannot be told
    /// apart and gives wrong heights. It is ignored by a tile that does not
    /// depend on it.
    pub fn read_tile_with_parent(
        &mut self,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        parent: &DecodedTile,
    ) -> Result<DecodedTile> {
        let record = self.read_record(lod, tile_x, tile_y)?;
        decode_tile_with_parent(&record, &self.metadata, lod, tile_x, tile_y, parent)
    }

    /// Read and decode the trailing rivers record. Empty [`Rivers`] when the
    /// record is empty (see [`TileReader::has_rivers`]).
    pub fn read_rivers(&mut self) -> Result<Rivers> {
        let (index, verify) = (self.metadata.rivers_blob(), self.verify);
        let blob = self.reader.read_blob(index, verify).map_err(table_err)?;
        rivers::decode_rivers(&blob)
    }

    /// Whether the table stores any rivers, answered from the blob-table index
    /// without reading the rivers record.
    pub fn has_rivers(&self) -> bool {
        self.reader
            .records()
            .get(self.metadata.rivers_blob())
            .map(|r| r.length)
            .unwrap_or(0)
            > 0
    }

    /// The stored bytes of a tile.
    fn read_record(&mut self, lod: u8, tile_x: u32, tile_y: u32) -> Result<Vec<u8>> {
        let (_, index) = locate_tile(&self.metadata, lod, tile_x, tile_y)?;

        let blob = self
            .reader
            .open_blob(index, self.verify)
            .map_err(table_err)?;
        read_blob_stream(blob, max_tile_record_size())
    }

    /// Describe tile `(tile_x, tile_y)` of level `lod`, reading only its
    /// record header.
    ///
    /// The payload checksum is never verified here, whatever `verify` was set
    /// to, since the payload is not read in full. A compressed body is not
    /// inflated, so [`TileInspect::uncompressed_bytes`] is what the header declares.
    pub fn inspect_tile(&mut self, lod: u8, tile_x: u32, tile_y: u32) -> Result<TileInspect> {
        let (_, index) = locate_tile(&self.metadata, lod, tile_x, tile_y)?;
        let length = self.reader.records()[index].length as usize;
        let mut prefix = [0u8; TILE_HEADER_SIZE];
        let prefix = &mut prefix[..length.min(TILE_HEADER_SIZE)];

        if length > 0 {
            self.reader
                .open_blob(index, false)
                .map_err(table_err)?
                .read_exact(prefix)
                .map_err(table_io_err)?;
        }
        inspect_tile_from_prefix(prefix, length, &self.metadata, lod, tile_x, tile_y)
    }

    /// [`TileReader::inspect_tile`] for every tile of level `lod`, row-major.
    pub fn level_tiles(&mut self, lod: u8) -> Result<Vec<TileInspect>> {
        let level = locate_level(&self.metadata, lod)?;
        let mut tiles = Vec::with_capacity(level.tile_count());
        for tile_y in 0..level.count_y {
            for tile_x in 0..level.count_x {
                tiles.push(self.inspect_tile(lod, tile_x, tile_y)?);
            }
        }
        Ok(tiles)
    }
}

impl<R: ReadAt> TileReader<R> {
    /// Positional variant of `read_tile`, usable concurrently through `&self`.
    pub fn read_tile_at(&self, lod: u8, tile_x: u32, tile_y: u32) -> Result<DecodedTile> {
        let record = self.read_record_at(lod, tile_x, tile_y)?;
        match needed_parent(&self.metadata, &record, lod, tile_x, tile_y) {
            Some((px, py)) => {
                // Each step goes one level up, so the chain ends.
                let parent = self.read_tile_at(lod + 1, px, py)?;
                decode_tile_with_parent(&record, &self.metadata, lod, tile_x, tile_y, &parent)
            }
            None => decode_tile(&record, &self.metadata, lod, tile_x, tile_y),
        }
    }

    /// Positional variant of `read_tile_with_parent`, usable concurrently
    /// through `&self`.
    pub fn read_tile_with_parent_at(
        &self,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        parent: &DecodedTile,
    ) -> Result<DecodedTile> {
        let record = self.read_record_at(lod, tile_x, tile_y)?;
        decode_tile_with_parent(&record, &self.metadata, lod, tile_x, tile_y, parent)
    }

    /// Positional variant of [`TileReader::read_rivers`], usable concurrently
    /// through `&self`.
    pub fn read_rivers_at(&self) -> Result<Rivers> {
        let blob = self
            .reader
            .read_blob_at(self.metadata.rivers_blob(), self.verify)
            .map_err(table_err)?;
        rivers::decode_rivers(&blob)
    }

    /// Positional variant of `read_record`.
    fn read_record_at(&self, lod: u8, tile_x: u32, tile_y: u32) -> Result<Vec<u8>> {
        let (_, index) = locate_tile(&self.metadata, lod, tile_x, tile_y)?;
        let blob = self
            .reader
            .open_blob_at(index, self.verify)
            .map_err(table_err)?;
        read_blob_stream(blob, max_tile_record_size())
    }

    /// Positional variant of `inspect_tile`, usable concurrently through `&self`.
    pub fn inspect_tile_at(&self, lod: u8, tile_x: u32, tile_y: u32) -> Result<TileInspect> {
        let (_, index) = locate_tile(&self.metadata, lod, tile_x, tile_y)?;
        let length = self.reader.records()[index].length as usize;
        let mut prefix = [0u8; TILE_HEADER_SIZE];
        let prefix = &mut prefix[..length.min(TILE_HEADER_SIZE)];
        if length > 0 {
            self.reader
                .open_blob_at(index, false)
                .map_err(table_err)?
                .read_exact(prefix)
                .map_err(table_io_err)?;
        }
        inspect_tile_from_prefix(prefix, length, &self.metadata, lod, tile_x, tile_y)
    }

    /// Positional variant of `level_tiles`.
    pub fn level_tiles_at(&self, lod: u8) -> Result<Vec<TileInspect>> {
        let level = locate_level(&self.metadata, lod)?;
        let mut tiles = Vec::with_capacity(level.tile_count());
        for tile_y in 0..level.count_y {
            for tile_x in 0..level.count_x {
                tiles.push(self.inspect_tile_at(lod, tile_x, tile_y)?);
            }
        }
        Ok(tiles)
    }
}

/// Coordinates of the parent that must be read to decode `record`, the
/// tile `(tile_x, tile_y)` of level `lod`. `None` for an independent record.
fn needed_parent(
    metadata: &Metadata,
    record: &[u8],
    lod: u8,
    tile_x: u32,
    tile_y: u32,
) -> Option<(u32, u32)> {
    let flags = u16::from_le_bytes(*record.first_chunk::<2>()?);
    if !metadata.may_depend_on_parent(lod) || flags & FLAG_PARENT_RESIDUAL == 0 {
        return None;
    }
    metadata.parent(lod, tile_x, tile_y)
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
    use std::io::Cursor;

    use super::*;
    use crate::format::{FIRST_TILE_BLOB, MAX_LOD};
    use crate::lod::{TileGeometry, downsample, extract_tile};
    use crate::metadata::{read_metadata, write_metadata};
    use crate::rivers::{River, RiverPoint};

    /// Encode little-endian f32 `data` and add it as a tile.
    fn add_bytes<W: std::io::Write + Seek>(
        writer: &mut TileWriter<W>,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        data: &[u8],
    ) -> Result<()> {
        let tile = writer.encoder()?.encode_bytes(data)?;
        writer.add_tile_at(lod, tile_x, tile_y, tile)
    }

    /// Encode f32 `data` and add it as a tile.
    fn add_f32<W: std::io::Write + Seek>(
        writer: &mut TileWriter<W>,
        lod: u8,
        tile_x: u32,
        tile_y: u32,
        data: &[f32],
    ) -> Result<()> {
        let tile = writer.encoder()?.encode_f32(data)?;
        writer.add_tile_at(lod, tile_x, tile_y, tile)
    }

    fn make_grid(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..height {
            for x in 0..width {
                out.extend_from_slice(&((x + y) as f32 * 0.1).to_le_bytes());
            }
        }
        out
    }

    /// `make_grid` with a few NaN holes: a block and scattered pixels.
    fn holey_grid(width: u32, height: u32) -> Vec<u8> {
        let mut out = make_grid(width, height);
        for y in 0..height {
            for x in 0..width {
                let block = (20..33).contains(&x) && (10..18).contains(&y);
                if block || (x * 7 + y * 13) % 41 == 0 {
                    let i = ((y * width + x) * 4) as usize;
                    out[i..i + 4].copy_from_slice(&f32::NAN.to_le_bytes());
                }
            }
        }
        out
    }

    #[test]
    fn parallel_encoding_matches_serial_writer() {
        let opts = TileOptions {
            stored_side: 16,
            border: 2,
            lod_count: Some(1),
            ..TileOptions::default()
        };
        let (w, h) = (60, 44);
        let grid = holey_grid(w, h);

        let tiles: Vec<(u32, u32, Vec<f32>)> = {
            let probe = TileWriter::new(Cursor::new(Vec::new()), w, h, opts.clone()).unwrap();
            let m = *probe.metadata();
            (0..m.count_y)
                .flat_map(|ty| (0..m.count_x).map(move |tx| (tx, ty)))
                .map(|(tx, ty)| {
                    let bytes = extract_tile(&grid, w, h, tx, ty, 16, 2).unwrap();
                    (tx, ty, heightmap::from_le_bytes(&bytes).unwrap())
                })
                .collect()
        };

        let mut serial = TileWriter::new(Cursor::new(Vec::new()), w, h, opts.clone()).unwrap();
        for (tx, ty, data) in &tiles {
            add_f32(&mut serial, 0, *tx, *ty, data).unwrap();
        }
        let serial = serial.finish().unwrap().into_inner();

        let mut writer = TileWriter::new(Cursor::new(Vec::new()), w, h, opts).unwrap();
        // One encoder per worker thread, each owning its Zstd context.
        let encoded: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = tiles
                .iter()
                .map(|(tx, ty, data)| {
                    let mut encoder = writer.encoder().unwrap();
                    s.spawn(move || (*tx, *ty, encoder.encode_f32(data).unwrap()))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (tx, ty, tile) in encoded {
            writer.add_tile_at(0, tx, ty, tile).unwrap();
        }
        assert_eq!(writer.finish().unwrap().into_inner(), serial);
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

    fn grid_float(data: &[u8], width: u32, x: u32, y: u32) -> f32 {
        let idx = ((y * width + x) as usize) * 4;
        f32::from_le_bytes([data[idx], data[idx + 1], data[idx + 2], data[idx + 3]])
    }

    /// Level-0-only options with raw, uncompressed tiles.
    fn opts_l0(stored_side: u32) -> TileOptions {
        TileOptions {
            stored_side,
            compress_qtq: false,
            file_compress: FileCompress::None,
            lod_count: Some(1),
            ..Default::default()
        }
    }

    /// Encode every level of a level-0 grid by filtering each tile with
    /// `TileGeometry::resample_tile`, in table order.
    fn encode_table(data: &[u8], width: u32, height: u32, opts: &TileOptions) -> Vec<u8> {
        let mut writer =
            TileWriter::new(Cursor::new(Vec::new()), width, height, opts.clone()).unwrap();
        let meta = *writer.metadata();
        let geom = TileGeometry::from_metadata(&meta);
        for level in meta.levels() {
            for ty in 0..level.count_y {
                for tx in 0..level.count_x {
                    let tile = geom
                        .resample_tile(data, width, height, tx, ty, level.lod)
                        .unwrap();
                    add_bytes(&mut writer, level.lod, tx, ty, &tile).unwrap();
                }
            }
        }
        writer.finish().unwrap().into_inner()
    }

    fn table_blobs(table: &[u8]) -> Vec<Vec<u8>> {
        let mut reader = blob_table::Reader::open(Cursor::new(table.to_vec())).unwrap();
        let mut blobs = Vec::with_capacity(reader.len());
        for i in 0..reader.len() {
            blobs.push(reader.read_blob(i, true).unwrap());
        }
        blobs
    }

    fn decode_level0(blobs: &[Vec<u8>]) -> Vec<DecodedTile> {
        let metadata = read_metadata(&blobs[0]).unwrap();
        let mut out = Vec::new();
        for ty in 0..metadata.count_y {
            for tx in 0..metadata.count_x {
                let idx = metadata.blob_index(0, tx, ty).unwrap();
                out.push(decode_tile(&blobs[idx], &metadata, 0, tx, ty).unwrap());
            }
        }
        out
    }

    /// Level-0 sample a stored tile pixel maps to.
    fn level0_coord(tile: &DecodedTile, sx: u32, sy: u32) -> (i64, i64) {
        let logical = i64::from(tile.logical_side());
        let left = i64::from(tile.border / 2);
        (
            i64::from(tile.tile_x) * logical + i64::from(sx) - left,
            i64::from(tile.tile_y) * logical + i64::from(sy) - left,
        )
    }

    /// Check every stored level-0 pixel against the source grid.
    fn check_level0(tiles: &[DecodedTile], data: &[u8], w: u32, h: u32, tolerance: f32) {
        for tile in tiles {
            for sy in 0..tile.stored_side {
                for sx in 0..tile.stored_side {
                    let (gx, gy) = level0_coord(tile, sx, sy);
                    let got = local_float(tile, sx, sy);
                    if gx >= 0 && gy >= 0 && (gx as u32) < w && (gy as u32) < h {
                        let expected = grid_float(data, w, gx as u32, gy as u32);
                        if expected.is_nan() {
                            assert!(got.is_nan(), "({gx},{gy}) should be a hole");
                        } else {
                            assert!(
                                (got - expected).abs() <= tolerance,
                                "tile ({},{}) local ({sx},{sy}): got {got}, expected {expected}",
                                tile.tile_x,
                                tile.tile_y
                            );
                        }
                    } else {
                        assert!(got.is_nan(), "outside-map halo should be NaN");
                    }
                }
            }
        }
    }

    fn metadata(count: (u32, u32), grid: (u32, u32), stored_side: u32, border: u8) -> Metadata {
        Metadata {
            count_x: count.0,
            count_y: count.1,
            stored_side,
            border,
            grid_width: grid.0,
            grid_height: grid.1,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            height_offset: 0.0,
            min_height: 0.0,
            max_height: 0.0,
            lod_count: 1,
            parent_depth: 0,
        }
    }

    /// 250x120 with 64/4 tiles: 5x2 level-0 tiles, 4 levels deep.
    fn lod_metadata() -> Metadata {
        Metadata {
            horizontal_scale: 2.0,
            lod_count: 4,
            ..metadata((5, 2), (250, 120), 64, 4)
        }
    }

    #[test]
    fn tile_reader_rejects_wrong_metadata_length() {
        let mut writer = blob_table::Writer::new(Cursor::new(Vec::new()), 1).unwrap();
        writer.add_blob(&[0u8; METADATA_SIZE + 1]).unwrap();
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
            vertical_scale: 2.5,
            min_height: -3.5,
            max_height: 7.25,
            lod_count: 3,
            ..lod_metadata()
        };
        let bytes = write_metadata(&m).unwrap();
        assert_eq!(bytes.len(), 56);
        assert_eq!(&bytes[0..4], &[0x4D, 0x54, 0x49, 0x4C]);
        assert_eq!(bytes[4], 6); // metadata version
        assert_eq!(bytes[30], 1); // quadtree layout
        assert_eq!(bytes[31], 4); // border
        assert_eq!(bytes[40], 3); // lod_count
        assert_eq!(bytes[41], 1); // tent filter
        assert_eq!(&bytes[42..46], &(-3.5f32).to_le_bytes());
        assert_eq!(&bytes[46..50], &7.25f32.to_le_bytes());
        assert!(bytes[50..56].iter().all(|&b| b == 0));
        assert_eq!(read_metadata(&bytes).unwrap(), m);
    }

    #[test]
    fn metadata_rejects_bad_fields() {
        let good = write_metadata(&lod_metadata()).unwrap();

        let mut v3 = good.clone();
        v3[4] = 3;
        let err = read_metadata(&v3).unwrap_err();
        assert!(matches!(err, Error::BadMetadata(ref s) if s.contains("version")));

        let mut row_major = good.clone();
        row_major[30] = 0;
        assert!(read_metadata(&row_major).is_err());

        let mut filter = good.clone();
        filter[41] = 2;
        assert!(read_metadata(&filter).is_err());

        for lod_count in [0u8, 5] {
            let mut bad = good.clone();
            bad[40] = lod_count;
            assert!(read_metadata(&bad).is_err(), "lod_count {lod_count}");
        }

        // Byte 50 is the parent depth, 0 here; the rest is reserved.
        for i in 51..56 {
            let mut reserved = good.clone();
            reserved[i] = 1;
            assert!(read_metadata(&reserved).is_err(), "reserved byte {i}");
        }

        for (min_height, max_height) in [(2.0, 1.0), (f32::NAN, 1.0), (0.0, f32::INFINITY)] {
            let m = Metadata {
                min_height,
                max_height,
                ..lod_metadata()
            };
            assert!(
                write_metadata(&m).is_err(),
                "range ({min_height}, {max_height})"
            );
        }

        for border in [0u8, 3, 64] {
            let m = Metadata {
                border,
                ..lod_metadata()
            };
            assert!(write_metadata(&m).is_err(), "border {border}");
        }
    }

    #[test]
    fn level_geometry_and_blob_index() {
        let m = lod_metadata();
        let levels: Vec<LevelInfo> = m.levels().collect();
        let level = |lod: u8, count: (u32, u32), grid: (u32, u32), first_blob: usize| LevelInfo {
            lod,
            factor: 1 << lod,
            stored_side: 64,
            logical: 60,
            count_x: count.0,
            count_y: count.1,
            grid_width: grid.0,
            grid_height: grid.1,
            first_blob,
        };
        assert_eq!(
            levels,
            vec![
                level(0, (5, 2), (250, 120), 2),
                level(1, (3, 1), (126, 61), 12),
                level(2, (2, 1), (64, 31), 15),
                level(3, (1, 1), (33, 16), 17),
            ]
        );
        assert_eq!(m.all_tile_count(), 16);
        assert_eq!(m.bounds_blob_len(), 16 * 8);
        assert_eq!(m.level(1).map(|l| l.lod), Some(1));
        assert_eq!(m.level(4), None);
        assert_eq!(m.blob_index(0, 4, 1), Some(11));
        assert_eq!(m.blob_index(1, 2, 0), Some(14));
        assert_eq!(m.blob_index(1, 0, 1), None);
        assert_eq!(m.blob_index(3, 0, 0), Some(17));
        assert_eq!(m.blob_index(4, 0, 0), None);
        assert_eq!(m.node_index(3, 0, 0), Some(15));
        assert!((levels[2].sample_spacing(&m) - 8.0).abs() < 1e-6);

        assert_eq!(m.parent(0, 4, 1), Some((2, 0)));
        assert_eq!(m.parent(2, 1, 0), Some((0, 0)));
        assert_eq!(m.parent(3, 0, 0), None);
        assert_eq!(m.parent(0, 5, 0), None);
        assert_eq!(
            m.children(1, 2, 0).collect::<Vec<_>>(),
            vec![(4, 0), (4, 1)]
        );
        assert_eq!(
            m.children(1, 0, 0).collect::<Vec<_>>(),
            vec![(0, 0), (1, 0), (0, 1), (1, 1)]
        );
        assert_eq!(m.children(0, 0, 0).count(), 0);
        assert_eq!(m.children(1, 3, 0).count(), 0);
    }

    #[test]
    fn max_lod_count_reaches_a_single_tile() {
        assert_eq!(Metadata::max_lod_count(1, 1), 1);
        assert_eq!(Metadata::max_lod_count(2, 1), 2);
        assert_eq!(Metadata::max_lod_count(3, 3), 3);
        assert_eq!(Metadata::max_lod_count(17, 12), 6);
        assert_eq!(Metadata::max_lod_count(1 << 20, 1), MAX_LOD + 1);
    }

    #[test]
    fn lod_count_option_is_validated() {
        // 42x42 with 16/2 tiles -> 3x3 level-0 tiles -> 3 levels at most.
        let writer = TileWriter::new(Cursor::new(Vec::new()), 42, 42, opts_l0(16)).unwrap();
        assert_eq!(writer.metadata().lod_count, 1);

        let full = TileOptions {
            lod_count: None,
            ..opts_l0(16)
        };
        let writer = TileWriter::new(Cursor::new(Vec::new()), 42, 42, full).unwrap();
        assert_eq!(writer.metadata().lod_count, 3);
        assert_eq!(writer.metadata().all_tile_count(), 9 + 4 + 1);

        for n in [0u8, 4] {
            let opts = TileOptions {
                lod_count: Some(n),
                ..opts_l0(16)
            };
            assert!(
                matches!(
                    TileWriter::new(Cursor::new(Vec::new()), 42, 42, opts),
                    Err(Error::InvalidArgument(_))
                ),
                "lod_count {n}"
            );
        }
    }

    #[test]
    fn border_validation_rejected() {
        for border in [0u8, 3, 16] {
            let opts = TileOptions {
                border,
                ..opts_l0(16)
            };
            assert!(
                TileWriter::new(Cursor::new(Vec::new()), 16, 16, opts).is_err(),
                "border {border}"
            );
        }
        let m = metadata((1, 1), (16, 16), 16, 16);
        assert!(write_metadata(&m).is_err());
    }

    /// Encode a holey grid at full depth, read every level back and check it
    /// against `downsample` + `extract_tile`, and the node bounds against the
    /// decoded samples.
    fn check_lod_roundtrip(opts: &TileOptions, tolerance: f32) {
        let (w, h) = (300u32, 200u32);
        let data = holey_grid(w, h);
        let table = encode_table(&data, w, h, opts);
        let reader = TileReader::open(Cursor::new(table), true).unwrap();
        let meta = *reader.metadata();
        assert_eq!(
            meta.lod_count,
            Metadata::max_lod_count(meta.count_x, meta.count_y)
        );
        let geom = TileGeometry::from_metadata(&meta);
        let left = u32::from(meta.border / 2);
        let logical = meta.logical_side();

        for level in meta.levels() {
            let (expected_level, gw, gh) = downsample(&data, w, h, level.lod).unwrap();
            assert_eq!((gw, gh), (level.grid_width, level.grid_height));

            for ty in 0..level.count_y {
                for tx in 0..level.count_x {
                    let tile = reader.read_tile_at(level.lod, tx, ty).unwrap();
                    assert_eq!((tile.lod, tile.tile_x, tile.tile_y), (level.lod, tx, ty));
                    assert_eq!(tile.stored_side, meta.stored_side);
                    let (x0, y0) = (tx * logical, ty * logical);
                    assert_eq!(tile.valid_x, x0..(x0 + logical).min(gw));
                    assert_eq!(tile.valid_y, y0..(y0 + logical).min(gh));

                    let expected = geom.extract_tile(&expected_level, gw, gh, tx, ty).unwrap();
                    for (i, (got, want)) in tile
                        .to_f32_vec()
                        .into_iter()
                        .zip(
                            expected
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c)),
                        )
                        .enumerate()
                    {
                        assert_eq!(
                            got.is_nan(),
                            want.is_nan(),
                            "lod {} tile ({tx},{ty}) pixel {i}: got {got}, want {want}",
                            level.lod
                        );
                        if !want.is_nan() {
                            assert!(
                                (got - want).abs() <= tolerance,
                                "lod {} tile ({tx},{ty}) pixel {i}: got {got}, want {want}",
                                level.lod
                            );
                        }
                    }

                    // The node bound holds the decoded mesh samples...
                    let (lo, hi) = reader.bounds().get(level.lod, tx, ty).unwrap();
                    let inside = |v: f32| v.is_nan() || (lo <= v && v <= hi);
                    for sy in left..=left + logical {
                        for sx in left..=left + logical {
                            let v = local_float(&tile, sx, sy);
                            assert!(
                                inside(v),
                                "lod {} tile ({tx},{ty}) ({sx},{sy}) = {v} outside [{lo}, {hi}]",
                                level.lod
                            );
                        }
                    }
                    // ...the parent's samples over the same area (the morph
                    // target)...
                    if let Some((px, py)) = meta.parent(level.lod, tx, ty) {
                        let parent = reader.read_tile_at(level.lod + 1, px, py).unwrap();
                        let half = logical / 2;
                        let (ox, oy) = (left + (tx & 1) * half, left + (ty & 1) * half);
                        for sy in oy..=oy + half {
                            for sx in ox..=ox + half {
                                let v = local_float(&parent, sx, sy);
                                assert!(inside(v), "lod {} tile ({tx},{ty}) parent", level.lod);
                            }
                        }
                    }
                    // ...and every child's bound.
                    for (cx, cy) in meta.children(level.lod, tx, ty) {
                        let (clo, chi) = reader.bounds().get(level.lod - 1, cx, cy).unwrap();
                        if !clo.is_nan() {
                            assert!(lo <= clo && chi <= hi, "child ({cx},{cy}) escapes parent");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lod_raw_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 32,
                border: 2,
                compress_qtq: false,
                file_compress: FileCompress::None,
                ..Default::default()
            },
            0.0,
        );
    }

    #[test]
    fn lod_raw_wide_border_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 64,
                border: 8,
                compress_qtq: false,
                file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
                ..Default::default()
            },
            0.0,
        );
    }

    #[test]
    fn lod_qtq_zstd_roundtrip() {
        check_lod_roundtrip(
            &TileOptions {
                stored_side: 32,
                border: 4,
                compress_qtq: true,
                file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
                accuracy: 0.05,
                ..Default::default()
            },
            0.05 + 1e-4,
        );
    }

    #[test]
    fn lod_writer_tile_count_enforced() {
        let opts = TileOptions {
            stored_side: 32,
            lod_count: None,
            ..opts_l0(32)
        };
        // 64x64 with 32/2 tiles -> L0 3x3, L1 2x2, L2 1x1 = 14 tiles.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 64, 64, opts.clone()).unwrap();
        let meta = *writer.metadata();
        assert_eq!(meta.all_tile_count(), 14);
        let tile = vec![0u8; 32 * 32 * 4];
        let mut order = Vec::new();
        for level in meta.levels() {
            for ty in 0..level.count_y {
                for tx in 0..level.count_x {
                    order.push((level.lod, tx, ty));
                    add_bytes(&mut writer, level.lod, tx, ty, &tile).unwrap();
                }
            }
        }
        assert_eq!(
            &order[8..],
            &[
                (0, 2, 2),
                (1, 0, 0),
                (1, 1, 0),
                (1, 0, 1),
                (1, 1, 1),
                (2, 0, 0)
            ]
        );
        assert!(matches!(
            add_bytes(&mut writer, 0, 0, 0, &tile),
            Err(Error::WriterState(_))
        ));
        assert!(writer.finish().is_ok());

        let mut short = TileWriter::new(Cursor::new(Vec::new()), 64, 64, opts).unwrap();
        for &(lod, tx, ty) in &order[..13] {
            add_bytes(&mut short, lod, tx, ty, &tile).unwrap();
        }
        assert!(matches!(short.finish(), Err(Error::WriterState(_))));
    }

    #[test]
    fn tile_writer_accepts_out_of_order_tiles() {
        // 42x42 with 16/2 tiles -> 3x3 = 9 tiles at level 0.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 42, 42, opts_l0(16)).unwrap();
        assert_eq!(writer.metadata().all_tile_count(), 9);

        let mut expected = [0.0f32; 9];
        for idx in (0..9u32).rev() {
            let (tx, ty) = (idx % 3, idx / 3);
            let value = idx as f32 + 1.0;
            add_f32(&mut writer, 0, tx, ty, &[value; 256]).unwrap();
            expected[idx as usize] = value;
        }

        let table = writer.finish().unwrap().into_inner();
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        for ty in 0..3 {
            for tx in 0..3 {
                let tile = reader.read_tile(0, tx, ty).unwrap();
                let want = expected[(ty * 3 + tx) as usize];
                assert_eq!(local_float(&tile, 0, 0), want);
                assert_eq!(local_float(&tile, 15, 15), want);
                assert_eq!(reader.bounds().get(0, tx, ty), Some((want, want)));
            }
        }
    }

    #[test]
    fn out_of_order_writes_give_the_same_table() {
        let (w, h) = (42u32, 42u32);
        let data = holey_grid(w, h);
        let opts = TileOptions {
            lod_count: None,
            ..opts_l0(16)
        };
        let in_order = encode_table(&data, w, h, &opts);

        let mut writer = TileWriter::new(Cursor::new(Vec::new()), w, h, opts).unwrap();
        let meta = *writer.metadata();
        let geom = TileGeometry::from_metadata(&meta);
        // Coarsest level first, each level in reverse row-major order.
        for level in meta.levels().collect::<Vec<_>>().into_iter().rev() {
            for ty in (0..level.count_y).rev() {
                for tx in (0..level.count_x).rev() {
                    let tile = geom.resample_tile(&data, w, h, tx, ty, level.lod).unwrap();
                    add_bytes(&mut writer, level.lod, tx, ty, &tile).unwrap();
                }
            }
        }
        let reversed = writer.finish().unwrap().into_inner();
        assert_eq!(table_blobs(&in_order), table_blobs(&reversed));
    }

    #[test]
    fn tile_writer_rejects_duplicate_tiles() {
        // 28x28 with 16/2 tiles -> 2x2.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 28, 28, opts_l0(16)).unwrap();
        let tile = vec![0u8; 16 * 16 * 4];

        add_bytes(&mut writer, 0, 1, 0, &tile).unwrap();
        assert!(matches!(
            add_bytes(&mut writer, 0, 1, 0, &tile),
            Err(Error::WriterState(_))
        ));

        // The writer remains usable after a rejected duplicate.
        add_bytes(&mut writer, 0, 0, 0, &tile).unwrap();
        add_bytes(&mut writer, 0, 0, 1, &tile).unwrap();
        add_bytes(&mut writer, 0, 1, 1, &tile).unwrap();
        assert!(writer.finish().is_ok());
    }

    #[test]
    fn tile_writer_rejects_invalid_tile_coordinates() {
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 28, 28, opts_l0(16)).unwrap();
        let tile = vec![0u8; 16 * 16 * 4];

        assert!(matches!(
            add_bytes(&mut writer, 0, 2, 0, &tile),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            add_bytes(&mut writer, 1, 0, 0, &tile),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn tile_writer_rejects_wrong_tile_data_length() {
        let opts = TileOptions {
            lod_count: None,
            ..opts_l0(16)
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 28, 28, opts).unwrap();

        assert!(matches!(
            add_bytes(&mut writer, 0, 0, 0, &[0u8; 4]),
            Err(Error::BadDataLength { .. })
        ));
        assert!(matches!(
            add_f32(&mut writer, 0, 0, 0, &[0.0; 10]),
            Err(Error::BadDataLength { .. })
        ));
        // Coarser levels use the same stored side, not a halved one.
        assert!(matches!(
            add_f32(&mut writer, 1, 0, 0, &[0.0; 64]),
            Err(Error::BadDataLength { .. })
        ));
        add_f32(&mut writer, 1, 0, 0, &[0.0; 256]).unwrap();
    }

    #[test]
    fn metadata_rejects_bad_counts() {
        // 250 / 62 = 4.03 -> ceil is 5, not 4.
        let m = metadata((4, 2), (250, 120), 64, 2);
        assert!(write_metadata(&m).is_err());
    }

    #[test]
    fn raw_roundtrip_exact_with_padding() {
        let (w, h) = (50u32, 30u32);
        let data = holey_grid(w, h);
        let opts = opts_l0(16);
        assert_eq!(opts.logical_size(), 14);
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        let meta = read_metadata(&blobs[0]).unwrap();
        assert_eq!((meta.count_x, meta.count_y), (4, 3));
        assert_eq!(
            (meta.stored_side, meta.border, meta.logical_side()),
            (16, 2, 14)
        );
        let tiles = decode_level0(&blobs);
        assert_eq!(tiles.len(), 12);
        check_level0(&tiles, &data, w, h, 0.0);
        assert_eq!(tiles[0].valid_x, 0..14);
        assert_eq!(tiles[3].valid_x, 42..50);
        assert_eq!(tiles[11].valid_y, 28..30);
    }

    #[test]
    fn qtq_roundtrip_tolerance() {
        let (w, h) = (64u32, 64u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            stored_side: 32,
            border: 4,
            compress_qtq: true,
            accuracy: 0.05,
            ..opts_l0(32)
        };
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        check_level0(&decode_level0(&blobs), &data, w, h, 0.05 + 1e-4);
    }

    #[test]
    fn zstd_raw_roundtrip_exact() {
        let (w, h) = (32u32, 32u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
            ..opts_l0(16)
        };
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        check_level0(&decode_level0(&blobs), &data, w, h, 0.0);
    }

    #[test]
    fn all_hole_tile() {
        let (w, h) = (14u32, 14u32);
        let data: Vec<u8> = (0..w * h).flat_map(|_| f32::NAN.to_le_bytes()).collect();
        let opts = TileOptions {
            compress_qtq: true,
            ..opts_l0(16)
        };
        let table = encode_table(&data, w, h, &opts);
        let blobs = table_blobs(&table);
        let tiles = decode_level0(&blobs);
        assert_eq!(tiles.len(), 1);
        assert!(tiles[0].min_height.is_nan());
        assert!(tiles[0].max_height.is_nan());
        assert!(tiles[0].to_f32_vec().iter().all(|v| v.is_nan()));
        let reader = TileReader::open(Cursor::new(table), true).unwrap();
        let (lo, hi) = reader.bounds().get(0, 0, 0).unwrap();
        assert!(lo.is_nan() && hi.is_nan());
        assert!(reader.metadata().min_height.is_nan());
        assert!(reader.metadata().max_height.is_nan());
    }

    #[test]
    fn writer_computes_global_height_range() {
        let (w, h) = (30u32, 20u32);
        let data = make_grid(w, h);
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for y in 0..h {
            for x in 0..w {
                let v = grid_float(&data, w, x, y);
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }

        // Raw tiles: the stored range is the exact source min/max.
        let blobs = table_blobs(&encode_table(&data, w, h, &opts_l0(16)));
        let meta = read_metadata(&blobs[0]).unwrap();
        assert_eq!((meta.min_height, meta.max_height), (lo, hi));

        // QTQ: the stored range is widened by accuracy to cover decoded samples.
        let accuracy = 0.05f32;
        let opts = TileOptions {
            stored_side: 32,
            border: 4,
            compress_qtq: true,
            accuracy,
            ..opts_l0(32)
        };
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        let meta = read_metadata(&blobs[0]).unwrap();
        let margin = |v: f32| accuracy + 8.0 * f32::EPSILON * v.abs().max(1.0);
        assert_eq!(
            (meta.min_height, meta.max_height),
            (lo - margin(lo), hi + margin(hi))
        );
    }

    fn header_only_record(flags: u16) -> Vec<u8> {
        let mut r = Vec::new();
        r.extend_from_slice(&flags.to_le_bytes());
        r.extend_from_slice(&0u32.to_le_bytes()); // data_size_before
        r.extend_from_slice(&0.0f32.to_le_bytes());
        r.extend_from_slice(&0.0f32.to_le_bytes());
        r
    }

    #[test]
    fn unknown_tile_flag_rejected() {
        let m = metadata((1, 1), (14, 14), 16, 2);
        assert!(decode_tile(&header_only_record(0x8000), &m, 0, 0, 0).is_err());
    }

    #[test]
    fn flatten_requires_qtq() {
        let m = metadata((1, 1), (14, 14), 16, 2);
        assert!(decode_tile(&header_only_record(FLAG_FLATTEN_OLS), &m, 0, 0, 0).is_err());
    }

    #[test]
    fn table_roundtrip_and_random_access() {
        // 40x24 with 16/2 tiles -> 3x2.
        let (w, h) = (40u32, 24u32);
        let data = make_grid(w, h);
        let opts = TileOptions {
            file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
            ..opts_l0(16)
        };
        let table = encode_table(&data, w, h, &opts);
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        assert_eq!(
            (reader.metadata().count_x, reader.metadata().count_y),
            (3, 2)
        );
        let tile = reader.read_tile(0, 2, 1).unwrap();
        assert_eq!((tile.tile_x, tile.tile_y), (2, 1));
        // Local (1, 1) is the core origin, level-0 sample (28, 14).
        assert_eq!(local_float(&tile, 1, 1), (28 + 14) as f32 * 0.1);
        let tile_at = reader.read_tile_at(0, 0, 0).unwrap();
        assert_eq!((tile_at.tile_x, tile_at.tile_y), (0, 0));
        assert!(reader.read_tile(0, 3, 0).is_err());
        assert!(reader.read_tile(1, 0, 0).is_err());
    }

    #[test]
    fn metadata_requires_exact_length() {
        let mut bytes = write_metadata(&metadata((1, 1), (14, 14), 16, 2)).unwrap();
        bytes.push(0);
        assert!(read_metadata(&bytes).is_err());
    }

    #[test]
    fn golden_raw_tile_header_and_bounds() {
        let data = make_grid(14, 14);
        let blobs = table_blobs(&encode_table(&data, 14, 14, &opts_l0(16)));
        assert_eq!(blobs.len(), 4);
        let record = &blobs[2];
        assert_eq!(record.len(), TILE_HEADER_SIZE + 16 * 16 * 4);
        assert_eq!(&record[0..2], &0u16.to_le_bytes());
        assert_eq!(&record[2..6], &(16u32 * 16 * 4).to_le_bytes());
        assert_eq!(&record[6..10], &0.0f32.to_le_bytes());
        let max = 26.0f32 * 0.1;
        assert_eq!(&record[10..14], &max.to_le_bytes());
        // Raw tiles: the bound is exact.
        assert_eq!(blobs[1].len(), 8);
        assert_eq!(&blobs[1][0..4], &0.0f32.to_le_bytes());
        assert_eq!(&blobs[1][4..8], &max.to_le_bytes());
    }

    #[test]
    fn flatten_tile_roundtrip() {
        let (w, h) = (30u32, 30u32);
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&((x * x + y * y) as f32).to_le_bytes());
            }
        }
        let opts = TileOptions {
            compress_qtq: true,
            accuracy: 0.5,
            ..opts_l0(32)
        };
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        let flags = u16::from_le_bytes([blobs[2][0], blobs[2][1]]);
        assert_ne!(flags & FLAG_FLATTEN_OLS, 0);
        check_level0(&decode_level0(&blobs), &data, w, h, 0.5 + 0.005);
    }

    #[test]
    fn qtq_zstd_mixed_holes_and_padding() {
        let (w, h) = (20u32, 20u32);
        let mut data = make_grid(w, h);
        data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        data[4 * 7..4 * 8].copy_from_slice(&f32::NAN.to_le_bytes());
        let opts = TileOptions {
            compress_qtq: true,
            file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
            accuracy: 0.05,
            ..opts_l0(16)
        };
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        let tiles = decode_level0(&blobs);
        assert_eq!(tiles.len(), 4);
        assert!(local_float(&tiles[0], 1, 1).is_nan());
        assert!(local_float(&tiles[0], 8, 1).is_nan());
        // Tile (1, 1) stores level-0 samples 13..=19 on each axis.
        let last = &tiles[3];
        assert!(local_float(last, 8, 8).is_nan());
        assert!((last.min_height - 2.6).abs() < 0.001);
        assert!((last.max_height - 3.8).abs() < 0.001);
    }

    fn flatten_blobs() -> Vec<Vec<u8>> {
        let mut data = Vec::new();
        for y in 0..14 {
            for x in 0..14 {
                data.extend_from_slice(&((x * x + y * y) as f32).to_le_bytes());
            }
        }
        let opts = TileOptions {
            compress_qtq: true,
            accuracy: 0.5,
            ..opts_l0(16)
        };
        table_blobs(&encode_table(&data, 14, 14, &opts))
    }

    #[test]
    fn malformed_flatten_division_is_rejected() {
        let blobs = flatten_blobs();
        let mut record = blobs[2].clone();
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
        let data = make_grid(14, 14);
        let opts = TileOptions {
            compress_qtq: true,
            ..opts_l0(16)
        };
        let blobs = table_blobs(&encode_table(&data, 14, 14, &opts));
        let mut record = blobs[2].clone();
        record.push(0xAA);
        let new_size = (record.len() - TILE_HEADER_SIZE) as u32;
        record[2..6].copy_from_slice(&new_size.to_le_bytes());
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert!(decode_tile(&record, &metadata, 0, 0, 0).is_err());
    }

    fn zstd_raw_blobs() -> Vec<Vec<u8>> {
        let data = make_grid(14, 14);
        let opts = TileOptions {
            file_compress: FileCompress::Zstd(DEFAULT_ZSTD_LEVEL),
            ..opts_l0(16)
        };
        table_blobs(&encode_table(&data, 14, 14, &opts))
    }

    #[test]
    fn zstd_trailing_garbage_is_rejected() {
        let blobs = zstd_raw_blobs();
        let mut record = blobs[2].clone();
        record.push(0xAA);
        let metadata = read_metadata(&blobs[0]).unwrap();
        let err = decode_tile(&record, &metadata, 0, 0, 0).unwrap_err();
        assert!(matches!(err, Error::Compression(_)));
    }

    #[test]
    fn declared_size_is_checked_before_zstd_decode() {
        let blobs = zstd_raw_blobs();
        let mut record = blobs[2].clone();
        record[2..6].copy_from_slice(&u32::MAX.to_le_bytes());
        let metadata = read_metadata(&blobs[0]).unwrap();
        assert!(decode_tile(&record, &metadata, 0, 0, 0).is_err());
    }

    #[test]
    fn invalid_direct_metadata_and_coordinates_are_rejected() {
        let mut m = metadata((1, 1), (14, 14), 16, 2);
        assert_eq!(m.all_tile_count(), 1);
        assert_eq!(m.blob_index(0, 0, 0), Some(FIRST_TILE_BLOB));
        assert_eq!(m.blob_index(0, 1, 0), None);
        assert!(decode_tile(&[], &m, 0, 1, 0).is_err());
        m.stored_side = 0;
        assert!(decode_tile(&[], &m, 0, 0, 0).is_err());
    }

    #[test]
    fn tile_reader_checksum_verification_toggle() {
        let data = make_grid(14, 14);
        let mut bytes = encode_table(&data, 14, 14, &opts_l0(16));

        // Corrupt one byte of the tile body (past the 14-byte clear header). A
        // raw body decodes fine, so only the blob-table CRC32C distinguishes a
        // corrupted payload.
        let payload_offset = {
            let probe = blob_table::Reader::open(Cursor::new(bytes.clone())).unwrap();
            probe.records()[FIRST_TILE_BLOB].offset as usize
        };
        bytes[payload_offset + TILE_HEADER_SIZE] ^= 0xFF;

        let mut verified = TileReader::open(Cursor::new(bytes.clone()), true).unwrap();
        assert!(verified.read_tile(0, 0, 0).is_err());

        let mut unchecked = TileReader::open(Cursor::new(bytes.clone()), false).unwrap();
        assert!(unchecked.read_tile(0, 0, 0).is_ok());

        let unchecked_at = TileReader::open(Cursor::new(bytes), false).unwrap();
        assert!(unchecked_at.read_tile_at(0, 0, 0).is_ok());
    }

    #[test]
    fn corrupted_bounds_are_rejected() {
        let data = make_grid(14, 14);
        let mut bytes = encode_table(&data, 14, 14, &opts_l0(16));
        let offset = {
            let probe = blob_table::Reader::open(Cursor::new(bytes.clone())).unwrap();
            probe.records()[BOUNDS_BLOB].offset as usize
        };
        bytes[offset] ^= 0xFF;
        // The bounds blob is always verified, even with `verify == false`.
        assert!(TileReader::open(Cursor::new(bytes), false).is_err());

        let m = metadata((1, 1), (14, 14), 16, 2);
        let pair = |lo: f32, hi: f32| [lo.to_le_bytes(), hi.to_le_bytes()].concat();
        assert!(bounds::decode_bounds(&pair(1.0, 2.0), &m).is_ok());
        assert!(bounds::decode_bounds(&pair(f32::NAN, f32::NAN), &m).is_ok());
        assert!(bounds::decode_bounds(&pair(2.0, 1.0), &m).is_err());
        assert!(bounds::decode_bounds(&pair(f32::NAN, 1.0), &m).is_err());
        assert!(bounds::decode_bounds(&pair(1.0, f32::INFINITY), &m).is_err());
        assert!(bounds::decode_bounds(&[0u8; 16], &m).is_err());
    }

    #[test]
    fn tile_writer_keeps_edges_as_given() {
        let opts = TileOptions {
            stored_side: 16,
            ..Default::default()
        };
        let writer = TileWriter::new(Cursor::new(Vec::new()), 17, 129, opts).unwrap();
        let m = writer.metadata();
        assert_eq!((m.grid_width, m.grid_height), (17, 129));
        assert_eq!((m.count_x, m.count_y), (2, 10));
        assert_eq!(m.lod_count, 5);
    }

    #[test]
    fn writer_state_and_argument_errors_are_typed() {
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts_l0(16)).unwrap();
        add_f32(&mut writer, 0, 0, 0, &[0.0; 256]).unwrap();
        assert!(matches!(
            add_f32(&mut writer, 0, 0, 0, &[0.0; 256]),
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
        let opts = TileOptions {
            stored_side: 8192,
            ..Default::default()
        };
        assert!(TileWriter::new(Cursor::new(Vec::new()), 16, 16, opts).is_err());
        let m = metadata((1, 1), (16, 16), 8192, 2);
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
    fn tile_rejects_infinite_heights() {
        let mut tile_data = vec![0u8; 16 * 16 * 4];
        tile_data[0..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts_l0(16)).unwrap();
        assert!(add_bytes(&mut writer, 0, 0, 0, &tile_data).is_err());
    }

    #[test]
    fn extract_and_downsample_feed_the_writer() {
        // The whole-grid path (`downsample` + `extract_tile`) produces the
        // same tiles as `resample_tile`.
        let (w, h) = (60u32, 33u32);
        let data = holey_grid(w, h);
        let opts = TileOptions {
            lod_count: None,
            ..opts_l0(16)
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), w, h, opts.clone()).unwrap();
        let meta = *writer.metadata();
        for level in meta.levels() {
            let (grid, gw, gh) = downsample(&data, w, h, level.lod).unwrap();
            for ty in 0..level.count_y {
                for tx in 0..level.count_x {
                    let tile = extract_tile(&grid, gw, gh, tx, ty, 16, 2).unwrap();
                    add_bytes(&mut writer, level.lod, tx, ty, &tile).unwrap();
                }
            }
        }
        let table = writer.finish().unwrap().into_inner();
        assert_eq!(
            table_blobs(&table),
            table_blobs(&encode_table(&data, w, h, &opts))
        );
    }

    #[test]
    fn tile_counts_follow_mesh_cells() {
        // 64/4 tiles have a 60-cell mesh: 61 vertices are exactly one tile,
        // 62 need a second one.
        let full = TileOptions {
            lod_count: None,
            ..opts_l0(64)
        };
        let opts = TileOptions { border: 4, ..full };
        for (side, count, lods) in [(1u32, 1u32, 1u8), (61, 1, 1), (62, 2, 2), (121, 2, 2)] {
            let writer =
                TileWriter::new(Cursor::new(Vec::new()), side, side, opts.clone()).unwrap();
            let m = writer.metadata();
            assert_eq!(
                (m.count_x, m.count_y, m.lod_count),
                (count, count, lods),
                "{side}"
            );
        }
        assert!(write_metadata(&metadata((2, 2), (61, 61), 64, 4)).is_err());

        // The single tile of a 61x61 map holds the closing edge vertex in its
        // halo.
        let (w, h) = (61u32, 61u32);
        let data = make_grid(w, h);
        let blobs = table_blobs(&encode_table(&data, w, h, &opts));
        let tiles = decode_level0(&blobs);
        assert_eq!(tiles.len(), 1);
        assert_eq!(local_float(&tiles[0], 62, 62), 120.0 * 0.1);
        check_level0(&tiles, &data, w, h, 0.0);
    }

    #[test]
    fn widened_bounds_stay_finite() {
        for value in [f32::MAX, -f32::MAX] {
            let opts = TileOptions {
                compress_qtq: true,
                ..opts_l0(16)
            };
            let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts).unwrap();
            add_f32(&mut writer, 0, 0, 0, &[value; 256]).unwrap();
            let table = writer.finish().unwrap().into_inner();
            let reader = TileReader::open(Cursor::new(table), true).unwrap();
            let (lo, hi) = reader.bounds().get(0, 0, 0).unwrap();
            assert!(lo.is_finite() && hi.is_finite(), "{value}: ({lo}, {hi})");
            assert!(lo <= value && value <= hi);
        }
    }

    #[test]
    fn children_of_out_of_range_tiles_are_empty() {
        let m = lod_metadata();
        assert_eq!(m.children(0, u32::MAX, 0).next(), None);
        assert_eq!(m.children(1, u32::MAX, u32::MAX).next(), None);
        assert_eq!(m.children(u8::MAX, 0, 0).next(), None);
        assert_eq!(m.parent(u8::MAX, 0, 0), None);
    }

    #[test]
    fn null_tile_roundtrip() {
        // 28x28 with 16/2 tiles -> 2x2 level-0 tiles.
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 28, 28, opts_l0(16)).unwrap();
        let tile = vec![0u8; 16 * 16 * 4];
        add_bytes(&mut writer, 0, 0, 0, &tile).unwrap();
        writer.add_null_tile_at(0, 1, 0).unwrap();
        add_bytes(&mut writer, 0, 0, 1, &tile).unwrap();
        add_bytes(&mut writer, 0, 1, 1, &tile).unwrap();
        let table = writer.finish().unwrap().into_inner();
        let blobs = table_blobs(&table);

        // Tile (1, 0) of level 0 is blob 3: a zero-length blob.
        assert!(blobs[2 + 1].is_empty());
        // Node 1 of the bounds blob is (NaN, NaN).
        let bound = &blobs[1][8..16];
        assert!(f32::from_le_bytes([bound[0], bound[1], bound[2], bound[3]]).is_nan());
        assert!(f32::from_le_bytes([bound[4], bound[5], bound[6], bound[7]]).is_nan());

        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        let null_tile = reader.read_tile(0, 1, 0).unwrap();
        assert!(null_tile.pixels.is_empty());
        assert!(null_tile.min_height.is_nan() && null_tile.max_height.is_nan());
        assert_eq!(
            (null_tile.lod, null_tile.tile_x, null_tile.tile_y),
            (0, 1, 0)
        );
        assert_eq!(null_tile.stored_side, 16);
        let (lo, hi) = reader.bounds().get(0, 1, 0).unwrap();
        assert!(lo.is_nan() && hi.is_nan());
        let real = reader.read_tile(0, 0, 0).unwrap();
        assert_eq!(real.pixels.len(), 16 * 16 * 4);
    }

    #[test]
    fn all_null_table_finishes() {
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts_l0(16)).unwrap();
        writer.add_null_tile_at(0, 0, 0).unwrap();
        let table = writer.finish().unwrap().into_inner();
        let reader = TileReader::open(Cursor::new(table), true).unwrap();
        assert!(reader.metadata().min_height.is_nan());
        assert!(reader.metadata().max_height.is_nan());
        let (lo, hi) = reader.bounds().get(0, 0, 0).unwrap();
        assert!(lo.is_nan() && hi.is_nan());
        let tile = reader.read_tile_at(0, 0, 0).unwrap();
        assert!(tile.pixels.is_empty());
    }

    #[test]
    fn decode_tile_accepts_empty_record() {
        let m = metadata((1, 1), (14, 14), 16, 2);
        let tile = decode_tile(&[], &m, 0, 0, 0).unwrap();
        assert!(tile.pixels.is_empty());
        assert!(tile.min_height.is_nan() && tile.max_height.is_nan());
    }

    #[test]
    fn decode_tile_rejects_short_record() {
        let m = metadata((1, 1), (14, 14), 16, 2);
        for len in 1..TILE_HEADER_SIZE {
            let record = vec![0u8; len];
            assert!(
                matches!(
                    decode_tile(&record, &m, 0, 0, 0),
                    Err(Error::TooShort { .. })
                ),
                "length {len}"
            );
        }
    }

    /// Every classification, against the raw blobs of the same table.
    #[test]
    fn inspect_tile_classifies_encodings() {
        let curved: Vec<u8> = (0..14u32)
            .flat_map(|y| (0..14u32).map(move |x| (x * x + y * y) as f32))
            .flat_map(f32::to_le_bytes)
            .collect();
        let flat = vec![0u8; 14 * 14 * 4];
        let cases = [
            (&curved, false, TileEncoding::Raw),
            (&flat, true, TileEncoding::Qtq),
            (&curved, true, TileEncoding::QtqFlatten),
        ];
        for (data, compress_qtq, encoding) in cases {
            for compressed in [false, true] {
                let file_compress = if compressed {
                    FileCompress::Zstd(DEFAULT_ZSTD_LEVEL)
                } else {
                    FileCompress::None
                };
                let opts = TileOptions {
                    compress_qtq,
                    file_compress,
                    accuracy: 0.5,
                    ..opts_l0(16)
                };
                let table = encode_table(data, 14, 14, &opts);
                let record = table_blobs(&table).swap_remove(FIRST_TILE_BLOB);
                let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
                let info = reader.inspect_tile(0, 0, 0).unwrap();
                assert_eq!((info.encoding, info.compressed), (encoding, compressed));
                assert_eq!(info.stored_bytes, record.len() as u64);
                assert_eq!(info.expanded_bytes, 16 * 16 * 4);
                let body = &record[TILE_HEADER_SIZE..];
                let body_len = if compressed {
                    zstd::decode_all(body).unwrap().len()
                } else {
                    body.len()
                };
                assert_eq!(info.uncompressed_bytes, body_len as u64);
            }
        }
    }

    #[test]
    fn level_tiles_lists_every_level() {
        let (w, h) = (42u32, 42u32);
        let opts = TileOptions {
            lod_count: None,
            ..opts_l0(16)
        };
        let table = encode_table(&holey_grid(w, h), w, h, &opts);
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        for level in reader.metadata().levels() {
            let tiles = reader.level_tiles(level.lod).unwrap();
            let at = reader.level_tiles_at(level.lod).unwrap();
            assert_eq!(tiles.len(), level.tile_count());
            assert_eq!(format!("{tiles:?}"), format!("{at:?}"));
            for (i, info) in tiles.iter().enumerate() {
                let i = i as u32;
                assert_eq!(
                    (info.lod, info.tile_x, info.tile_y),
                    (level.lod, i % level.count_x, i / level.count_x)
                );
            }
        }
        assert!(matches!(
            reader.level_tiles(3),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            reader.level_tiles_at(3),
            Err(Error::InvalidArgument(_))
        ));
        assert!(reader.inspect_tile(0, 3, 0).is_err());
    }

    #[test]
    fn inspect_tile_of_null_tile() {
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts_l0(16)).unwrap();
        writer.add_null_tile_at(0, 0, 0).unwrap();
        let table = writer.finish().unwrap().into_inner();
        let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
        let info = reader.inspect_tile(0, 0, 0).unwrap();
        assert_eq!(info.encoding, TileEncoding::Null);
        assert!(!info.compressed);
        assert_eq!(
            (
                info.stored_bytes,
                info.uncompressed_bytes,
                info.expanded_bytes
            ),
            (0, 0, 0)
        );
        assert!(info.min_height.is_nan() && info.max_height.is_nan());
    }

    #[test]
    fn inspect_tile_rejects_bad_records() {
        let bad_flags = header_only_record(0x8000);
        for record in [&bad_flags[..], &[0u8; 5]] {
            let mut writer = blob_table::Writer::new(Cursor::new(Vec::new()), 4).unwrap();
            let m = metadata((1, 1), (14, 14), 16, 2);
            writer.add_blob(&write_metadata(&m).unwrap()).unwrap();
            writer.add_blob(&[0u8; 8]).unwrap();
            writer.add_blob(record).unwrap();
            writer.add_blob(&[]).unwrap(); // empty rivers record
            let table = writer.finish().unwrap().into_inner();
            let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
            assert!(reader.inspect_tile(0, 0, 0).is_err());
            assert!(reader.inspect_tile_at(0, 0, 0).is_err());
        }
    }

    #[test]
    fn add_null_tile_at_rejects_duplicate_and_bad_coords() {
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 28, 28, opts_l0(16)).unwrap();
        writer.add_null_tile_at(0, 0, 0).unwrap();
        assert!(matches!(
            writer.add_null_tile_at(0, 0, 0),
            Err(Error::WriterState(_))
        ));
        assert!(matches!(
            writer.add_null_tile_at(0, 2, 0),
            Err(Error::InvalidArgument(_))
        ));
        // The writer remains usable after rejected calls.
        let tile = vec![0u8; 16 * 16 * 4];
        add_bytes(&mut writer, 0, 1, 0, &tile).unwrap();
        add_bytes(&mut writer, 0, 0, 1, &tile).unwrap();
        add_bytes(&mut writer, 0, 1, 1, &tile).unwrap();
        assert!(writer.finish().is_ok());
    }

    /// Two rivers with varying width and depth, inside a 14x14 grid.
    fn rivers_sample() -> Rivers {
        Rivers {
            rivers: vec![
                River {
                    points: vec![
                        RiverPoint {
                            x: 1.5,
                            y: 2.0,
                            width: 3.0,
                            depth: 0.25,
                        },
                        RiverPoint {
                            x: 4.0,
                            y: 6.5,
                            width: 5.0,
                            depth: 1.5,
                        },
                    ],
                },
                River {
                    points: vec![
                        RiverPoint {
                            x: 0.0,
                            y: 0.0,
                            width: 1.0,
                            depth: 0.0,
                        },
                        RiverPoint {
                            x: 2.0,
                            y: 2.0,
                            width: 2.0,
                            depth: 0.5,
                        },
                        RiverPoint {
                            x: 6.0,
                            y: 3.0,
                            width: 4.0,
                            depth: 1.0,
                        },
                    ],
                },
            ],
        }
    }

    /// A one-tile 14x14 table with `rivers` stored.
    fn table_with_rivers(file_compress: FileCompress, rivers: &Rivers) -> Vec<u8> {
        let opts = TileOptions {
            file_compress,
            ..opts_l0(16)
        };
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts).unwrap();
        writer.add_rivers(rivers).unwrap();
        add_bytes(&mut writer, 0, 0, 0, &vec![0u8; 16 * 16 * 4]).unwrap();
        writer.finish().unwrap().into_inner()
    }

    /// A table holding `blobs` in order.
    fn rebuild_table(blobs: &[Vec<u8>]) -> Vec<u8> {
        let mut writer =
            blob_table::Writer::new(Cursor::new(Vec::new()), blobs.len() as u32).unwrap();
        for blob in blobs {
            writer.add_blob(blob).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn rivers_roundtrip_through_the_table() {
        for file_compress in [FileCompress::None, FileCompress::Zstd(DEFAULT_ZSTD_LEVEL)] {
            let table = table_with_rivers(file_compress, &rivers_sample());
            let blobs = table_blobs(&table);
            assert_eq!(blobs.len(), 4);
            assert!(!blobs[3].is_empty(), "rivers record must have a body");
            // The header carries the river count.
            assert_eq!(
                u32::from_le_bytes([blobs[3][6], blobs[3][7], blobs[3][8], blobs[3][9]]),
                2
            );

            let mut reader = TileReader::open(Cursor::new(table), true).unwrap();
            assert!(reader.has_rivers());
            assert_eq!(reader.read_rivers().unwrap(), rivers_sample());
            assert_eq!(reader.read_rivers_at().unwrap(), rivers_sample());
            // The tile still reads.
            assert_eq!(reader.read_tile(0, 0, 0).unwrap().pixels.len(), 16 * 16 * 4);
        }
    }

    #[test]
    fn table_without_rivers_reads_back_empty_rivers() {
        let table = encode_table(&make_grid(14, 14), 14, 14, &opts_l0(16));
        let blobs = table_blobs(&table);
        assert_eq!(blobs.len(), 4);
        assert!(blobs[3].is_empty(), "rivers record must be empty");

        let reader = TileReader::open(Cursor::new(table), true).unwrap();
        assert!(!reader.has_rivers());
        assert_eq!(reader.read_rivers_at().unwrap(), Rivers::default());
    }

    #[test]
    fn add_rivers_validates_and_rejects_a_second_call() {
        let mut writer = TileWriter::new(Cursor::new(Vec::new()), 14, 14, opts_l0(16)).unwrap();
        let outside = Rivers {
            rivers: vec![River {
                points: vec![
                    RiverPoint {
                        x: 0.0,
                        y: 0.0,
                        width: 1.0,
                        depth: 0.0,
                    },
                    RiverPoint {
                        x: 14.5,
                        y: 0.0,
                        width: 1.0,
                        depth: 0.0,
                    },
                ],
            }],
        };
        assert!(matches!(
            writer.add_rivers(&outside),
            Err(Error::BadRivers(_))
        ));
        let invalid = Rivers {
            rivers: vec![River {
                points: vec![RiverPoint {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    depth: 0.0,
                }],
            }],
        };
        assert!(matches!(
            writer.add_rivers(&invalid),
            Err(Error::BadRivers(_))
        ));

        // The rejected calls left the record free.
        writer.add_rivers(&rivers_sample()).unwrap();
        assert!(matches!(
            writer.add_rivers(&rivers_sample()),
            Err(Error::WriterState(_))
        ));
        add_bytes(&mut writer, 0, 0, 0, &vec![0u8; 16 * 16 * 4]).unwrap();
        let table = writer.finish().unwrap().into_inner();
        let reader = TileReader::open(Cursor::new(table), true).unwrap();
        assert_eq!(reader.read_rivers_at().unwrap(), rivers_sample());
    }

    #[test]
    fn record_count_must_include_the_rivers_record() {
        let blobs = table_blobs(&table_with_rivers(FileCompress::None, &rivers_sample()));

        let missing = rebuild_table(&blobs[..blobs.len() - 1]);
        assert!(matches!(
            TileReader::open(Cursor::new(missing), true),
            Err(Error::BadMetadata(_))
        ));

        let mut extra = blobs.clone();
        extra.push(Vec::new());
        let extra = rebuild_table(&extra);
        assert!(matches!(
            TileReader::open(Cursor::new(extra), true),
            Err(Error::BadMetadata(_))
        ));
    }

    #[test]
    fn metadata_keeps_bytes_51_to_56_reserved() {
        let m = lod_metadata();
        let bytes = write_metadata(&m).unwrap();
        assert!(bytes[51..56].iter().all(|&b| b == 0));
        assert_eq!(m.rivers_blob(), FIRST_TILE_BLOB + m.all_tile_count());
        assert_eq!(m.record_count(), FIRST_TILE_BLOB + m.all_tile_count() + 1);
    }
}
