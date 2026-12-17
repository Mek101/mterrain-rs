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
pub const FLAG_COMPRESSION_FASTLZ: u16 = 32;
pub const FLAG_COMPRESSION_DEFLATE: u16 = 64;
pub const FLAG_COMPRESSION_ZSTD: u16 = 128;
pub const FLAG_COMPRESSION_GZIP: u16 = 256;

pub const FLATTEN_MIN_HEIGHT_DIFF: f32 = 10.0;
pub const FLATTEN_SECTION_WIDTH: u32 = 8;
#[allow(dead_code)]
pub const FLATTEN_HEADER_SIZE: usize = 1;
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

/// Second-stage (file) compression, mirroring `MResource::FileCompress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileCompress {
    #[default]
    None,
    FastLz,
    Deflate,
    Zstd,
    Gzip,
}

impl FileCompress {
    pub const fn flag(self) -> u16 {
        match self {
            Self::None => 0,
            Self::FastLz => FLAG_COMPRESSION_FASTLZ,
            Self::Deflate => FLAG_COMPRESSION_DEFLATE,
            Self::Zstd => FLAG_COMPRESSION_ZSTD,
            Self::Gzip => FLAG_COMPRESSION_GZIP,
        }
    }

    pub fn from_flags(flags: u16) -> Result<Self> {
        let mut found = Self::None;
        for (flag, variant) in [
            (FLAG_COMPRESSION_FASTLZ, Self::FastLz),
            (FLAG_COMPRESSION_DEFLATE, Self::Deflate),
            (FLAG_COMPRESSION_ZSTD, Self::Zstd),
            (FLAG_COMPRESSION_GZIP, Self::Gzip),
        ] {
            if flags & flag != 0 {
                if found != Self::None {
                    return Err(Error::BadFlags(
                        "multiple file-compression flags set".into(),
                    ));
                }
                found = variant;
            }
        }
        Ok(found)
    }
}
