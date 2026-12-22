//! Tiled-storage metadata blob (blob 0 of a blob-table).

use crate::format::{
    MAX_LOD, MAX_TILE_SIZE, METADATA_MAGIC, METADATA_SIZE, METADATA_VERSION, MIN_TILE_SIZE,
    TILE_LAYOUT_ROW_MAJOR,
};
use crate::header::{read_f32, read_u16, read_u32, write_f32, write_u16, write_u32};
use crate::{Error, Result};

/// Shared metadata stored in blob 0 of a tiled blob-table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metadata {
    /// Tile columns at level 0.
    pub count_x: u32,
    /// Tile rows at level 0.
    pub count_y: u32,
    /// Stored tile side length in pixels (power of two), including the halo border.
    pub stored_side: u32,
    /// Total tile halo border in pixels across each axis. The unique logical core
    /// of each tile is `stored_side - border` pixels.
    pub border: u8,
    /// Total map width in pixels at level 0, without tile borders.
    pub grid_width: u32,
    /// Total map height in pixels at level 0, without tile borders.
    pub grid_height: u32,
    /// World units per pixel vertically.
    pub vertical_scale: f32,
    /// World units per level-0 pixel horizontally.
    pub horizontal_scale: f32,
    /// Sea-level height in world units.
    pub height_offset: f32,
    /// Set of stored LOD levels: bit `k` set means level `k` (the map
    /// box-resampled to the level's target grid) is present. Bit 0 (full
    /// resolution) is mandatory.
    pub lod_mask: u16,
}

/// Geometry of one stored LOD level.
///
/// Level `lod` holds the level-0 map box-resampled to the level's target grid
/// (`count * logical` per axis), re-tiled with a halved stored side
/// (`stored_side >> lod`) and the constant halo `border`. All sizes are in
/// level pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelInfo {
    /// LOD exponent (0 = full resolution).
    pub lod: u8,
    /// Nominal downsampling factor `2^lod` (the stored side ratio). With a
    /// non-zero border the actual sample-spacing ratio is
    /// `logical0 / logical`; use [`LevelInfo::sample_spacing`] for geometry.
    pub factor: u32,
    /// Stored tile side at this level: `stored_side >> lod` (power of two).
    pub stored_side: u32,
    /// Unique logical core side at this level: `stored_side - border`.
    pub logical: u32,
    /// Level grid width in pixels (the box-resampled target).
    pub grid_width: u32,
    /// Level grid height in pixels (the box-resampled target).
    pub grid_height: u32,
    /// Tile columns at this level (constant across levels).
    pub count_x: u32,
    /// Tile rows at this level (constant across levels).
    pub count_y: u32,
    /// Blob index of this level's tile `(0, 0)`; its tiles follow row-major.
    pub first_blob: usize,
}

impl LevelInfo {
    /// Number of tiles at this level.
    pub fn tile_count(&self) -> usize {
        (self.count_x as usize).saturating_mul(self.count_y as usize)
    }

    /// World size of one sample cell (interval) at this level, uniform across
    /// tiles: `horizontal_scale * (stored_side - border) / logical`. Level 0 is
    /// padded to `count * logical`, so every tile shares this spacing.
    ///
    /// Placement is cell-based: tile `(tx, ty)` covers world cells
    /// `[tx*logical, (tx+1)*logical)`, so its left/bottom edge sits at
    /// `tx * logical * sample_spacing`. A mesh built from a tile needs
    /// `logical + 1` samples per side to span those `logical` cells (the extra
    /// sample is the shared edge, restored by
    /// `decode(expand_two_plus_one = true)`).
    pub fn sample_spacing(&self, metadata: &Metadata) -> f32 {
        let logical0 = metadata.stored_side - metadata.border as u32;
        metadata.horizontal_scale * (logical0 as f32 / self.logical as f32)
    }
}

impl Metadata {
    /// Total number of tiles across all levels (and therefore of tile blobs
    /// after blob 0).
    pub fn tile_count(self) -> usize {
        self.levels()
            .fold(0usize, |acc, l| acc.saturating_add(l.tile_count()))
    }

    /// Logical tile size at level 0: the unique (non-halo) core of each tile.
    pub fn logical_side(self) -> u32 {
        self.stored_side.saturating_sub(self.border as u32)
    }

    /// Stored levels in table order (increasing `lod`).
    pub fn levels(self) -> impl Iterator<Item = LevelInfo> {
        let mut first_blob = 1usize;
        (0..=MAX_LOD)
            .filter(move |&k| self.lod_mask & (1 << k) != 0)
            .map(move |k| {
                let info = self.level_shape(k, first_blob);
                first_blob = first_blob.saturating_add(info.tile_count());
                info
            })
    }

    /// Geometry of level `lod`, or `None` if that level is not stored.
    pub fn level(self, lod: u8) -> Option<LevelInfo> {
        if lod > MAX_LOD || self.lod_mask & (1 << lod) == 0 {
            return None;
        }
        self.levels().find(|l| l.lod == lod)
    }

    fn level_shape(self, lod: u8, first_blob: usize) -> LevelInfo {
        let stored_side = self.stored_side >> lod;
        let logical = stored_side - self.border as u32;

        // Every level's grid is `count * logical` (level 0 included): the
        // caller pads level 0 to `count * logical0` so tile boundaries stay
        // aligned across LODs.
        let grid_width = self.count_x.saturating_mul(logical);
        let grid_height = self.count_y.saturating_mul(logical);

        LevelInfo {
            lod,
            factor: 1u32 << lod,
            stored_side,
            logical,
            grid_width,
            grid_height,
            count_x: self.count_x,
            count_y: self.count_y,
            first_blob,
        }
    }

    /// Blob index (0-based) of tile `(tx, ty)` of level `lod` in the table.
    pub fn blob_index(self, lod: u8, tx: u32, ty: u32) -> Option<usize> {
        let level = self.level(lod)?;
        if tx >= level.count_x || ty >= level.count_y {
            return None;
        }

        let index = (level.first_blob as u64)
            .checked_add((ty as u64) * (level.count_x as u64) + (tx as u64))?;
        usize::try_from(index).ok()
    }
}

/// Serialize `metadata` into the fixed 48-byte blob-0 payload.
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
    out[30] = TILE_LAYOUT_ROW_MAJOR;
    out[31] = metadata.border;
    write_f32(&mut out, 32, metadata.horizontal_scale);
    write_f32(&mut out, 36, metadata.height_offset);
    write_u16(&mut out, 40, metadata.lod_mask);
    // Bytes 42..48 are reserved and left zero.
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
            "unsupported metadata version {}",
            data[4]
        )));
    }
    if data[5] != 0 {
        return Err(Error::BadMetadata(
            "reserved metadata flags must be 0".into(),
        ));
    }
    if data[30] != TILE_LAYOUT_ROW_MAJOR {
        return Err(Error::BadMetadata("unsupported tile layout".into()));
    }
    if data[42..METADATA_SIZE].iter().any(|&b| b != 0) {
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
        lod_mask: read_u16(data, 40),
    };
    validate(&metadata)?;
    Ok(metadata)
}

pub(crate) fn validate(metadata: &Metadata) -> Result<()> {
    if metadata.count_x == 0 || metadata.count_y == 0 {
        return Err(Error::BadMetadata("tile counts must be >= 1".into()));
    }
    if metadata.lod_mask & 1 == 0 {
        return Err(Error::BadMetadata(
            "lod_mask must include level 0 (full resolution)".into(),
        ));
    }
    if metadata.stored_side < MIN_TILE_SIZE
        || metadata.stored_side > MAX_TILE_SIZE
        || !metadata.stored_side.is_power_of_two()
    {
        return Err(Error::BadMetadata(format!(
            "stored tile size must be a power of two in {MIN_TILE_SIZE}..={MAX_TILE_SIZE}"
        )));
    }
    if metadata.border as u32 >= metadata.stored_side {
        return Err(Error::BadMetadata(format!(
            "border {} must leave at least one logical pixel (border < stored width {})",
            metadata.border, metadata.stored_side
        )));
    }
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
    let expected_x = metadata.grid_width.div_ceil(metadata.logical_side());
    let expected_y = metadata.grid_height.div_ceil(metadata.logical_side());
    if metadata.count_x != expected_x || metadata.count_y != expected_y {
        return Err(Error::BadMetadata(format!(
            "tile counts ({}, {}) do not match ceil(grid/logical) = ({}, {})",
            metadata.count_x, metadata.count_y, expected_x, expected_y
        )));
    }
    // Every stored LOD must keep a power-of-two tile of at least MIN_TILE_SIZE
    // and a non-empty logical core once the constant border is carved out.
    for k in 0..=MAX_LOD {
        if metadata.lod_mask & (1 << k) != 0 {
            let stored = metadata.stored_side >> k;
            if stored < MIN_TILE_SIZE {
                return Err(Error::BadMetadata(format!(
                    "lod {k} would need a stored tile of {stored} px, below the minimum {MIN_TILE_SIZE}"
                )));
            }
            if stored <= metadata.border as u32 {
                return Err(Error::BadMetadata(format!(
                    "lod {k} would have an empty logical core (stored {stored} px, border {})",
                    metadata.border
                )));
            }
        }
    }
    // Total tiles over all levels; `1 + total` records must fit a table (u32).
    let mut total = 0u64;
    for level in metadata.levels() {
        let count = (level.count_x as u64) * (level.count_y as u64);
        total = total
            .checked_add(count)
            .ok_or_else(|| Error::BadMetadata("tile count overflow".into()))?;
    }
    if total >= u32::MAX as u64 {
        return Err(Error::BadMetadata("too many tiles for a table".into()));
    }
    usize::try_from(total).map_err(|_| Error::BadMetadata("tile count overflow".into()))?;
    Ok(())
}
