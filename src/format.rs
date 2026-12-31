//! Format constants and enums mirroring Godot's `Image::Format` and the
//! `MResource` compression enums.

use crate::{Error, Result};

pub const MAGIC_NUM: u8 = 77;
pub const CURRENT_VERSION: u8 = 0;

pub const HEADER_SIZE: usize = 12;
pub const HEIGHTMAP_HEADER_SIZE: usize = 20;

pub const FLAGS_INDEX: usize = 2;
pub const FORMAT_INDEX: usize = 4;
pub const WIDTH_INDEX: usize = 6;
pub const DATA_SIZE_INDEX: usize = 8;
pub const MIN_HEIGHT_INDEX: usize = 12;
pub const MAX_HEIGHT_INDEX: usize = 16;

pub const FLAG_IS_HEIGHT_MAP: u16 = 1;
pub const FLAG_FLATTEN_OLS: u16 = 2;
pub const FLAG_COMPRESSION_QTQ: u16 = 4;
pub const FLAG_COMPRESSION_QOI: u16 = 8;
pub const FLAG_COMPRESSION_PNG: u16 = 16;
pub const FLAG_COMPRESSION_ZSTD: u16 = 128;
pub const FLAG_PARENT_RESIDUAL: u16 = 256;

/// Flag bits valid on a generic (non-heightmap) image.
pub const KNOWN_IMAGE_FLAGS: u16 =
    FLAG_COMPRESSION_QOI | FLAG_COMPRESSION_PNG | FLAG_COMPRESSION_ZSTD;
/// Flag bits valid on a heightmap.
pub const KNOWN_HEIGHTMAP_FLAGS: u16 =
    FLAG_IS_HEIGHT_MAP | FLAG_FLATTEN_OLS | FLAG_COMPRESSION_QTQ | FLAG_COMPRESSION_ZSTD;

pub const FLATTEN_MIN_HEIGHT_DIFF: f32 = 10.0;
pub const FLATTEN_SECTION_WIDTH: u32 = 8;
pub const FLATTEN_SECTION_HEADER_SIZE: usize = 4;

pub const QTQ_HEADER_SIZE: usize = 9;
pub const MIN_BLOCK_SIZE: u32 = 4;

/// Godot 4 `Image::Format` values supported by the MResource codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    L8 = 0,
    R8 = 2,
    Rgb8 = 4,
    Rgba8 = 5,
    Rf = 8,
}

impl Format {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::L8),
            2 => Ok(Self::R8),
            4 => Ok(Self::Rgb8),
            5 => Ok(Self::Rgba8),
            8 => Ok(Self::Rf),
            other => Err(Error::BadFormat(other)),
        }
    }

    /// Bytes per pixel, matching `MImage::get_format_pixel_size`.
    pub const fn pixel_size(self) -> usize {
        match self {
            Self::L8 | Self::R8 => 1,
            Self::Rgb8 => 3,
            Self::Rgba8 | Self::Rf => 4,
        }
    }

    /// Channel count for QOI, or `None` if the format is not QOI-supported.
    pub const fn qoi_channels(self) -> Option<u8> {
        match self {
            Self::Rgb8 => Some(3),
            Self::Rgba8 => Some(4),
            _ => None,
        }
    }

    /// Whether PNG encoding is supported for this format.
    pub const fn supports_png(self) -> bool {
        matches!(self, Self::Rgb8 | Self::Rgba8 | Self::L8)
    }
}

/// First-stage (image) compression, mirroring `MResource::Compress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compress {
    #[default]
    None,
    Qoi,
    Png,
}

impl Compress {
    pub const fn flag(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Qoi => FLAG_COMPRESSION_QOI,
            Self::Png => FLAG_COMPRESSION_PNG,
        }
    }
}

/// Default Zstd compression level used when decoding reconstructs a
/// [`FileCompress`] value or when an explicit level is not supplied.
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;
/// Lowest valid Zstd compression level accepted by this crate.
pub const ZSTD_LEVEL_MIN: i32 = 1;
/// Highest valid Zstd compression level accepted by this crate.
pub const ZSTD_LEVEL_MAX: i32 = 22;

/// Second-stage (file) compression, mirroring `MResource::FileCompress`.
///
/// The [`FileCompress::Zstd`] variant carries the Zstd compression level
/// (`1..=22`, see [`ZSTD_LEVEL_MIN`] and [`ZSTD_LEVEL_MAX`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileCompress {
    #[default]
    None,
    Zstd(i32),
}

impl FileCompress {
    pub const fn flag(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Zstd(_) => FLAG_COMPRESSION_ZSTD,
        }
    }

    pub const fn from_flags(flags: u16) -> Self {
        if flags & FLAG_COMPRESSION_ZSTD != 0 {
            Self::Zstd(DEFAULT_ZSTD_LEVEL)
        } else {
            Self::None
        }
    }

    /// The Zstd compression level carried by this value, or `None` for
    /// [`FileCompress::None`].
    pub const fn zstd_level(self) -> Option<i32> {
        match self {
            Self::None => None,
            Self::Zstd(level) => Some(level),
        }
    }
}

// ---------------------------------------------------------------------------
// Tiled storage (blob-table container)
// ---------------------------------------------------------------------------

/// Magic for the tiled metadata blob ("MTIL" interpreted little-endian).
pub const METADATA_MAGIC: u32 = 0x4C49_544D;
/// Metadata blob format version.
pub const METADATA_VERSION: u8 = 6;
/// Highest LOD exponent a table may store; a table holds at most
/// `MAX_LOD + 1` levels.
pub const MAX_LOD: u8 = 15;
/// Fixed size in bytes of the tiled metadata blob (blob 0).
pub const METADATA_SIZE: usize = 56;
/// Blob index of the tiled metadata blob.
pub const METADATA_BLOB: usize = 0;
/// Blob index of the node-bounds blob.
pub const BOUNDS_BLOB: usize = 1;
/// Blob index of the first tile record (level 0, tile `(0, 0)`).
pub const FIRST_TILE_BLOB: usize = 2;
/// Bytes per node in the bounds blob: `f32` min then `f32` max.
pub const BOUNDS_NODE_SIZE: usize = 8;
/// Fixed size in bytes of a per-tile clear header.
pub const TILE_HEADER_SIZE: usize = 14;
/// Minimum tile width/height in pixels (8 is unsafe for FLATTEN).
pub const MIN_TILE_SIZE: u32 = 16;
/// Maximum tile width/height in pixels for the tiled format. This keeps raw
/// tiles at 64 MiB and all current QTQ 32-bit size arithmetic in range.
pub const MAX_TILE_SIZE: u32 = 4096;
/// Quadtree tile layout id: constant stored side, tile counts halving per
/// level, row-major within a level.
pub const TILE_LAYOUT_QUADTREE: u8 = 1;
/// LOD filter id: vertex-centred tent (cascaded `[1 2 1] / 4`) from level 0.
pub const LOD_FILTER_TENT: u8 = 1;
/// Fixed size in bytes of the rivers record's clear header: flags u16,
/// uncompressed body size u32 and river count u32.
pub const RIVERS_HEADER_SIZE: usize = 10;
/// Bytes per river centerline point: `x, y, width, depth` (four f32).
pub const RIVER_POINT_SIZE: usize = 16;
/// Minimum centerline points per river.
pub const RIVER_MIN_POINTS: usize = 2;
/// Flag bits valid on a rivers record (only Zstd body compression).
pub const KNOWN_RIVER_FLAGS: u16 = FLAG_COMPRESSION_ZSTD;
