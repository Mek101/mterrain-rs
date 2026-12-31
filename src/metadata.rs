//! Tiled-storage metadata blob (blob 0 of a blob-table).
//!
//! The levels of a table form a quadtree, as CDLOD expects: every level
//! stores tiles of the same `stored_side` with the same halo `border`, so the
//! logical core `L = stored_side - border` is constant, and level `k` has
//! `ceil(count / 2^k)` tiles per axis. Tile `(tx, ty)` of level `k` is the
//! parent of tiles `(2tx..=2tx+1, 2ty..=2ty+1)` of level `k - 1`.
//!
//! Samples are vertices on a global lattice: level-`k` vertex `i` sits on
//! level-0 vertex `i * 2^k`, so the spacing ratio between consecutive levels
//! is exactly 2. Tile `(tx, ty)` of level `k` holds level-`k` vertices
//! `tx * L - border / 2 .. tx * L - border / 2 + stored_side` per axis; its
//! core starts at `tx * L` and its mesh spans the `L + 1` vertices
//! `tx * L ..= (tx + 1) * L`, the last one being the first vertex of the next
//! tile (always inside the halo, since `border >= 2`).

use crate::format::{
    BOUNDS_NODE_SIZE, FIRST_TILE_BLOB, LOD_FILTER_TENT, MAX_LOD, MAX_TILE_SIZE, METADATA_MAGIC,
    METADATA_SIZE, METADATA_VERSION, MIN_TILE_SIZE, TILE_LAYOUT_QUADTREE,
};
use crate::header::{read_f32, read_u32, write_f32, write_u32};
use crate::{Error, Result};

/// Shared metadata stored in blob 0 of a tiled blob-table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metadata {
    /// Tile columns at level 0: `max(1, ceil((grid_width - 1) / logical))`,
    /// the tiles whose meshes span the map's `grid_width - 1` cells.
    pub count_x: u32,
    /// Tile rows at level 0 (see `count_x`).
    pub count_y: u32,
    /// Stored tile side length in pixels (power of two), including the halo
    /// border. Constant across levels.
    pub stored_side: u32,
    /// Total tile halo border in pixels across each axis (even, `>= 2`),
    /// constant across levels. The unique logical core of each tile is
    /// `stored_side - border` pixels.
    pub border: u8,
    /// Total map width in level-0 samples, without tile borders.
    pub grid_width: u32,
    /// Total map height in level-0 samples, without tile borders.
    pub grid_height: u32,
    /// World units per pixel vertically.
    pub vertical_scale: f32,
    /// World units per level-0 pixel horizontally.
    pub horizontal_scale: f32,
    /// Sea-level height in world units.
    pub height_offset: f32,
    /// Whole-map minimum non-hole height in world units, widened by the
    /// encoding accuracy (when QTQ is used) so it covers every decoded
    /// sample. Tiles share this single range so same-LOD neighbours quantize
    /// identically and meet without cracks. `NaN` when the map is all holes.
    pub min_height: f32,
    /// Whole-map maximum non-hole height in world units (see `min_height`).
    pub max_height: f32,
    /// Number of stored levels: levels `0..lod_count`, contiguous. At most
    /// [`Metadata::max_lod_count`].
    pub lod_count: u8,
    /// Longest chain of tiles that depend on their parent, as written with
    /// [`crate::TileOptions::parent_depth`]; 0 if every tile is independent.
    /// Ask [`Metadata::may_depend_on_parent`] about a level.
    pub parent_depth: u8,
}

/// Geometry of one stored LOD level.
///
/// Level `lod` holds the level-0 map filtered onto the vertex lattice of
/// spacing `2^lod`, tiled with the table's constant `stored_side` and halo
/// `border`. Sizes are in level samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelInfo {
    /// LOD exponent (0 = full resolution).
    pub lod: u8,
    /// Level-0 samples per level sample: exactly `2^lod`.
    pub factor: u32,
    /// Stored tile side (constant across levels).
    pub stored_side: u32,
    /// Unique logical core side: `stored_side - border` (constant).
    pub logical: u32,
    /// Tile columns at this level: `ceil(count_x / 2^lod)`.
    pub count_x: u32,
    /// Tile rows at this level: `ceil(count_y / 2^lod)`.
    pub count_y: u32,
    /// Vertices per row that carry map data: `ceil((grid_width - 1) / 2^lod)
    /// + 1`, so the last one reaches (or passes) the map's right edge.
    pub grid_width: u32,
    /// Vertices per column that carry map data (see `grid_width`).
    pub grid_height: u32,
    /// Blob index of this level's tile `(0, 0)`; its tiles follow row-major.
    pub first_blob: usize,
}

impl LevelInfo {
    /// World distance between two neighbouring vertices of this level:
    /// `horizontal_scale * 2^lod`.
    pub fn sample_spacing(&self, metadata: &Metadata) -> f32 {
        metadata.horizontal_scale * self.factor as f32
    }

    /// Number of tiles in this level.
    pub fn tile_count(&self) -> usize {
        (self.count_x as usize).saturating_mul(self.count_y as usize)
    }
}

/// Whether a parent chain limit of `depth` lets level `lod` depend on the
/// level above it.
pub(crate) fn depth_allows_dependency(depth: u8, lod: u8) -> bool {
    let period = u16::from(depth) + 1;
    u16::from(lod) % period != u16::from(depth)
}

/// Level-0 tiles needed along an axis of `extent` samples. A tile's mesh
/// spans `logical` cells (`logical + 1` vertices, the last one shared with
/// the next tile), so `extent` vertices need `ceil((extent - 1) / logical)`
/// tiles, and at least one.
pub(crate) fn level0_tile_count(extent: u32, logical: u32) -> u32 {
    extent.saturating_sub(1).div_ceil(logical.max(1)).max(1)
}

/// Number of level-`lod` vertices that carry data from a level-0 axis of
/// `extent` samples: `ceil((extent - 1) / 2^lod) + 1`.
pub(crate) fn level_extent(extent: u32, lod: u8) -> u32 {
    (extent.saturating_sub(1)).div_ceil(1u32 << lod) + 1
}

impl Metadata {
    /// Most levels a table with `count_x x count_y` level-0 tiles can hold:
    /// levels are added until a single tile covers the map, capped at
    /// `MAX_LOD + 1`.
    pub fn max_lod_count(count_x: u32, count_y: u32) -> u8 {
        let widest = count_x.max(count_y).max(1);
        let depth = widest.next_power_of_two().trailing_zeros() + 1;
        depth.min(u32::from(MAX_LOD) + 1) as u8
    }

    /// Tile columns and rows of level `lod`.
    pub fn level_counts(&self, lod: u8) -> (u32, u32) {
        let step = 1u32 << lod.min(31);
        (self.count_x.div_ceil(step), self.count_y.div_ceil(step))
    }

    /// Total number of tiles across all levels (and therefore of tile blobs
    /// after the metadata and bounds blobs).
    pub fn all_tile_count(&self) -> usize {
        self.levels()
            .fold(0usize, |n, l| n.saturating_add(l.tile_count()))
    }

    /// Logical tile size: the unique (non-halo) core of each tile.
    pub fn logical_side(self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// Stored levels in table order (increasing `lod`).
    pub fn levels(self) -> impl Iterator<Item = LevelInfo> {
        let mut first_blob = FIRST_TILE_BLOB;
        (0..self.lod_count.min(MAX_LOD + 1)).map(move |k| {
            let info = self.level_shape(k, first_blob);
            first_blob = first_blob.saturating_add(info.tile_count());
            info
        })
    }

    /// Geometry of level `lod`, or `None` if that level is not stored.
    pub fn level(self, lod: u8) -> Option<LevelInfo> {
        if lod >= self.lod_count {
            return None;
        }

        self.levels().nth(lod as usize)
    }

    fn level_shape(self, lod: u8, first_blob: usize) -> LevelInfo {
        let (count_x, count_y) = self.level_counts(lod);

        LevelInfo {
            lod,
            factor: 1u32 << lod,
            stored_side: self.stored_side,
            logical: self.logical_side(),
            count_x,
            count_y,
            grid_width: level_extent(self.grid_width, lod),
            grid_height: level_extent(self.grid_height, lod),
            first_blob,
        }
    }

    /// Blob index of tile `(tx, ty)` of level `lod` in the table.
    pub fn blob_index(self, lod: u8, tx: u32, ty: u32) -> Option<usize> {
        let level = self.level(lod)?;
        if tx >= level.count_x || ty >= level.count_y {
            return None;
        }

        let index = (level.first_blob as u64)
            .checked_add((ty as u64) * (level.count_x as u64) + (tx as u64))?;
        usize::try_from(index).ok()
    }

    /// Index of node `(tx, ty)` of level `lod` in the bounds blob (the
    /// tile's blob index minus 2: blobs 0 and 1 hold the metadata and the
    /// bounds).
    pub fn node_index(self, lod: u8, tx: u32, ty: u32) -> Option<usize> {
        Some(self.blob_index(lod, tx, ty)? - FIRST_TILE_BLOB)
    }

    /// Parent `(tx, ty)` (at level `lod + 1`) of tile `(tx, ty)` of level
    /// `lod`, or `None` for a top-level or out-of-range tile.
    pub fn parent(self, lod: u8, tx: u32, ty: u32) -> Option<(u32, u32)> {
        self.blob_index(lod, tx, ty)?;
        if lod + 1 >= self.lod_count {
            return None;
        }
        Some((tx >> 1, ty >> 1))
    }

    /// Children `(tx, ty)` (at level `lod - 1`) of tile `(tx, ty)` of level
    /// `lod`: up to four, fewer along the map's right and bottom edges. Empty
    /// for level 0 or an out-of-range tile.
    pub fn children(self, lod: u8, tx: u32, ty: u32) -> impl Iterator<Item = (u32, u32)> {
        let valid = lod > 0 && self.blob_index(lod, tx, ty).is_some();
        let (cx, cy) = if valid {
            self.level_counts(lod - 1)
        } else {
            (0, 0)
        };

        // Check validity before doubling: an out-of-range `tx` could
        // overflow. In range, `tx < ceil(count / 2^lod)` keeps `2 * tx + 1`
        // within u32.
        (0..4u32).filter_map(move |q| {
            if !valid {
                return None;
            }
            let (x, y) = (2 * tx + (q & 1), 2 * ty + (q >> 1));
            (x < cx && y < cy).then_some((x, y))
        })
    }

    /// Whether tiles of level `lod` may need their parent tile, of level
    /// `lod + 1`, to be decoded. Answered without reading the table.
    ///
    /// `false` is definite: no tile of the level needs a parent. `true` means
    /// that each tile may or may not; [`crate::TileInspect::parent_dependency`]
    /// tells for one tile. A consumer holding the parent can skip that check
    /// and pass it to [`crate::TileReader::read_tile_with_parent`], which
    /// ignores it for an independent tile.
    pub fn may_depend_on_parent(self, lod: u8) -> bool {
        u16::from(lod) + 1 < u16::from(self.lod_count)
            && depth_allows_dependency(self.parent_depth, lod)
    }

    /// Exact byte length of the bounds blob.
    pub fn bounds_blob_len(self) -> usize {
        self.all_tile_count().saturating_mul(BOUNDS_NODE_SIZE)
    }

    /// Blob index of the trailing rivers record, the first one after the last
    /// tile. Every table has that record; it is empty when `river_count == 0`.
    pub fn rivers_blob(self) -> usize {
        FIRST_TILE_BLOB.saturating_add(self.all_tile_count())
    }

    /// Total number of records in the table: metadata, bounds, every tile and
    /// the trailing rivers record.
    pub fn record_count(self) -> usize {
        self.rivers_blob().saturating_add(1)
    }
}

/// Serialize `metadata` into the fixed 56-byte blob-0 payload.
pub fn write_metadata(metadata: &Metadata) -> Result<Vec<u8>> {
    validate(metadata)?;
    let mut out = vec![0u8; METADATA_SIZE];
    write_u32(&mut out, 0, METADATA_MAGIC);
    out[4] = METADATA_VERSION;
    out[5] = 0; // flags reserved
    write_u32(&mut out, 6, metadata.count_x);
    write_u32(&mut out, 10, metadata.count_y);
    write_u32(&mut out, 14, metadata.stored_side);
    write_u32(&mut out, 18, metadata.grid_width);
    write_u32(&mut out, 22, metadata.grid_height);
    write_f32(&mut out, 26, metadata.vertical_scale);
    out[30] = TILE_LAYOUT_QUADTREE;
    out[31] = metadata.border;
    write_f32(&mut out, 32, metadata.horizontal_scale);
    write_f32(&mut out, 36, metadata.height_offset);
    out[40] = metadata.lod_count;
    out[41] = LOD_FILTER_TENT;
    write_f32(&mut out, 42, metadata.min_height);
    write_f32(&mut out, 46, metadata.max_height);
    out[50] = metadata.parent_depth;
    // Bytes 51..56 are reserved and left zero.
    Ok(out)
}

/// Parse and validate a blob-0 metadata payload.
pub fn read_metadata(data: &[u8]) -> Result<Metadata> {
    if data.len() < METADATA_SIZE {
        return Err(Error::TooShort {
            needed: METADATA_SIZE,
            got: data.len(),
        });
    }
    if data.len() != METADATA_SIZE {
        return Err(Error::BadMetadata(format!(
            "metadata must be exactly {METADATA_SIZE} bytes, got {}",
            data.len()
        )));
    }
    if read_u32(data, 0) != METADATA_MAGIC {
        return Err(Error::BadMetadata("bad metadata magic".into()));
    }
    if data[4] != METADATA_VERSION {
        return Err(Error::BadMetadata(format!(
            "unsupported metadata version {} (expected {METADATA_VERSION})",
            data[4]
        )));
    }
    if data[5] != 0 {
        return Err(Error::BadMetadata(
            "reserved metadata flags must be 0".into(),
        ));
    }
    if data[30] != TILE_LAYOUT_QUADTREE {
        return Err(Error::BadMetadata("unsupported tile layout".into()));
    }
    if data[41] != LOD_FILTER_TENT {
        return Err(Error::BadMetadata(format!(
            "unsupported LOD filter {}",
            data[41]
        )));
    }
    if data[51..METADATA_SIZE].iter().any(|&b| b != 0) {
        return Err(Error::BadMetadata(
            "reserved metadata bytes must be 0".into(),
        ));
    }

    let metadata = Metadata {
        count_x: read_u32(data, 6),
        count_y: read_u32(data, 10),
        stored_side: read_u32(data, 14),
        border: data[31],
        grid_width: read_u32(data, 18),
        grid_height: read_u32(data, 22),
        vertical_scale: read_f32(data, 26),
        horizontal_scale: read_f32(data, 32),
        height_offset: read_f32(data, 36),
        min_height: read_f32(data, 42),
        max_height: read_f32(data, 46),
        lod_count: data[40],
        parent_depth: data[50],
    };
    validate(&metadata)?;
    Ok(metadata)
}

/// Validate a border against a stored tile side: even (so the logical core
/// is even and parent vertices land on every other child vertex), at least 2
/// (so every tile holds its mesh's closing edge vertex) and smaller than the
/// tile.
pub(crate) fn check_border(border: u8, stored_side: u32) -> std::result::Result<(), String> {
    if border < 2 || !border.is_multiple_of(2) {
        return Err(format!("border {border} must be even and >= 2"));
    }
    if u32::from(border) >= stored_side {
        return Err(format!(
            "border {border} must leave at least one logical pixel (border < stored size {stored_side})"
        ));
    }
    Ok(())
}

pub(crate) fn validate(metadata: &Metadata) -> Result<()> {
    if metadata.count_x == 0 || metadata.count_y == 0 {
        return Err(Error::BadMetadata("tile counts must be >= 1".into()));
    }
    if metadata.stored_side < MIN_TILE_SIZE
        || metadata.stored_side > MAX_TILE_SIZE
        || !metadata.stored_side.is_power_of_two()
    {
        return Err(Error::BadMetadata(format!(
            "stored tile size must be a power of two in {MIN_TILE_SIZE}..={MAX_TILE_SIZE}"
        )));
    }
    check_border(metadata.border, metadata.stored_side).map_err(Error::BadMetadata)?;
    if metadata.grid_width == 0 || metadata.grid_height == 0 {
        return Err(Error::BadMetadata("grid dimensions must be >= 1".into()));
    }
    if !(metadata.vertical_scale.is_finite() && metadata.vertical_scale > 0.0) {
        return Err(Error::BadMetadata(
            "vertical_scale must be finite and > 0".into(),
        ));
    }
    if !(metadata.horizontal_scale.is_finite() && metadata.horizontal_scale > 0.0) {
        return Err(Error::BadMetadata(
            "horizontal_scale must be finite and > 0".into(),
        ));
    }
    if !metadata.height_offset.is_finite() {
        return Err(Error::BadMetadata("height_offset must be finite".into()));
    }
    let hole = metadata.min_height.is_nan() && metadata.max_height.is_nan();
    if !hole
        && !(metadata.min_height.is_finite()
            && metadata.max_height.is_finite()
            && metadata.min_height <= metadata.max_height)
    {
        return Err(Error::BadMetadata(format!(
            "global height range ({}, {}) must be finite with min <= max, or both NaN",
            metadata.min_height, metadata.max_height
        )));
    }
    let expected_x = level0_tile_count(metadata.grid_width, metadata.logical_side());
    let expected_y = level0_tile_count(metadata.grid_height, metadata.logical_side());
    if metadata.count_x != expected_x || metadata.count_y != expected_y {
        return Err(Error::BadMetadata(format!(
            "tile counts ({}, {}) do not match max(1, ceil((grid - 1) / logical)) = ({}, {})",
            metadata.count_x, metadata.count_y, expected_x, expected_y
        )));
    }
    let max_lods = Metadata::max_lod_count(metadata.count_x, metadata.count_y);
    if metadata.lod_count == 0 || metadata.lod_count > max_lods {
        return Err(Error::BadMetadata(format!(
            "lod_count {} must be in 1..={max_lods} for {}x{} level-0 tiles",
            metadata.lod_count, metadata.count_x, metadata.count_y
        )));
    }

    // Total tiles over all levels; metadata + bounds + tiles + the rivers
    // record must fit a table (u32 record count).
    let total = metadata
        .levels()
        .try_fold(0u64, |n, l| {
            n.checked_add(u64::from(l.count_x) * u64::from(l.count_y))
        })
        .ok_or_else(|| Error::BadMetadata("tile count overflow".into()))?;
    if total + FIRST_TILE_BLOB as u64 + 1 > u64::from(u32::MAX) {
        return Err(Error::BadMetadata("too many tiles for a table".into()));
    }
    usize::try_from(total)
        .ok()
        .and_then(|t| t.checked_mul(BOUNDS_NODE_SIZE))
        .ok_or_else(|| Error::BadMetadata("tile count overflow".into()))?;

    Ok(())
}
