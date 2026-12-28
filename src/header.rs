//! Little-endian byte helpers and MResource header parse/serialize.

use crate::format::*;
use crate::{Error, Result};

#[inline]
pub fn read_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

#[inline]
pub fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

#[inline]
pub fn read_f32(data: &[u8], offset: usize) -> f32 {
    f32::from_bits(read_u32(data, offset))
}

#[inline]
pub fn write_u16(data: &mut [u8], offset: usize, value: u16) {
    data[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

#[inline]
pub fn write_u32(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[inline]
pub fn write_f32(data: &mut [u8], offset: usize, value: f32) {
    write_u32(data, offset, value.to_bits());
}

/// Parsed MResource header.
#[derive(Debug, Clone)]
pub struct Header {
    pub flags: u16,
    pub format: Format,
    pub width: u32,
    pub data_size_before_file_compress: u32,
    pub min_height: Option<f32>,
    pub max_height: Option<f32>,
}

impl Header {
    pub fn is_heightmap(&self) -> bool {
        self.flags & FLAG_IS_HEIGHT_MAP != 0
    }

    pub fn header_size(&self) -> usize {
        if self.is_heightmap() {
            HEIGHTMAP_HEADER_SIZE
        } else {
            HEADER_SIZE
        }
    }

    /// Validate flag/format/width invariants. Called by the decoder after
    /// parsing a header.
    pub fn validate(&self) -> Result<()> {
        if !self.width.is_power_of_two() {
            return Err(Error::BadWidth(self.width));
        }

        if self.is_heightmap() {
            let unknown = self.flags & !KNOWN_HEIGHTMAP_FLAGS;
            if unknown != 0 {
                return Err(Error::BadFlags(format!(
                    "unknown heightmap flags {unknown:#06x}"
                )));
            }
            if self.format != Format::Rf {
                return Err(Error::BadFlags("heightmap requires FORMAT_RF".into()));
            }
            if self.flags & FLAG_FLATTEN_OLS != 0 && self.flags & FLAG_COMPRESSION_QTQ == 0 {
                return Err(Error::BadFlags("FLATTEN requires QTQ".into()));
            }
        } else {
            let unknown = self.flags & !KNOWN_IMAGE_FLAGS;
            if unknown != 0 {
                return Err(Error::BadFlags(format!(
                    "unknown image flags {unknown:#06x}"
                )));
            }
            if self.format == Format::Rf {
                return Err(Error::BadFlags(
                    "FORMAT_RF requires the heightmap flag".into(),
                ));
            }
            if self.flags & FLAG_COMPRESSION_QOI != 0 && self.flags & FLAG_COMPRESSION_PNG != 0 {
                return Err(Error::BadFlags("QOI and PNG are mutually exclusive".into()));
            }
        }

        Ok(())
    }

    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < HEADER_SIZE {
            return Err(Error::TooShort {
                needed: HEADER_SIZE,
                got: data.len(),
            });
        }
        if data[0] != MAGIC_NUM {
            return Err(Error::BadMagic(data[0]));
        }
        if data[1] != CURRENT_VERSION {
            return Err(Error::BadVersion(data[1]));
        }
        let flags = read_u16(data, FLAGS_INDEX);
        let format = Format::from_u8(data[FORMAT_INDEX])?;
        let width = read_u16(data, WIDTH_INDEX) as u32;
        if width == 0 {
            return Err(Error::BadWidth(width));
        }
        let data_size_before_file_compress = read_u32(data, DATA_SIZE_INDEX);
        let (min_height, max_height) = if flags & FLAG_IS_HEIGHT_MAP != 0 {
            if data.len() < HEIGHTMAP_HEADER_SIZE {
                return Err(Error::TooShort {
                    needed: HEIGHTMAP_HEADER_SIZE,
                    got: data.len(),
                });
            }
            (
                Some(read_f32(data, MIN_HEIGHT_INDEX)),
                Some(read_f32(data, MAX_HEIGHT_INDEX)),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            flags,
            format,
            width,
            data_size_before_file_compress,
            min_height,
            max_height,
        })
    }

    /// Serialize the header into a fresh buffer of the appropriate size.
    pub fn serialize(&self) -> Vec<u8> {
        let size = self.header_size();
        let mut out = vec![0u8; size];
        out[0] = MAGIC_NUM;
        out[1] = CURRENT_VERSION;
        write_u16(&mut out, FLAGS_INDEX, self.flags);
        out[FORMAT_INDEX] = self.format as u8;
        write_u16(&mut out, WIDTH_INDEX, self.width as u16);
        write_u32(
            &mut out,
            DATA_SIZE_INDEX,
            self.data_size_before_file_compress,
        );
        if let (Some(min), Some(max)) = (self.min_height, self.max_height) {
            write_f32(&mut out, MIN_HEIGHT_INDEX, min);
            write_f32(&mut out, MAX_HEIGHT_INDEX, max);
        }
        out
    }
}
