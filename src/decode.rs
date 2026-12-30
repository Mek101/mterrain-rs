//! Top-level decoding of an MResource payload.

use crate::compress;
use crate::format::*;
use crate::header::Header;
use crate::heightmap;
use crate::image;
use crate::{Error, Result};

/// A decoded MResource image.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub format: Format,
    /// Stored width (power of two).
    pub width: u32,
    pub flags: u16,
    pub min_height: Option<f32>,
    pub max_height: Option<f32>,
    /// Raw pixel bytes in the image's native format.
    pub pixels: Vec<u8>,
}

impl DecodedImage {
    /// Copy the pixels out as f32 values (only valid for `Format::Rf`).
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        if self.format != Format::Rf {
            return Err(Error::Unsupported("not a FORMAT_RF image".into()));
        }
        heightmap::from_le_bytes(&self.pixels)
    }
}

/// Default [`DecodeOptions::max_output_bytes`]: 256 MiB
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 1 << 28;

/// Limits applied by [`decode`].
#[derive(Debug, Clone, Copy)]
pub struct DecodeOptions {
    /// Largest decoded pixel buffer (`width * width * bytes per pixel`) the
    /// decoder will allocate, and also the largest declared body size it will
    /// inflate. A tiny QTQ payload can declare a 32768 x 32768 heightmap (4
    /// GiB), so raise this only for trusted large assets.
    pub max_output_bytes: usize,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }
}

/// Decode an MResource payload, failing with [`Error::OutputTooLarge`]
/// before allocating anything beyond `options.max_output_bytes`.
pub fn decode(payload: &[u8], options: &DecodeOptions) -> Result<DecodedImage> {
    let header = Header::parse(payload)?;
    header.validate()?;

    let pixel_size = header.format.pixel_size();
    // Checked: on 32-bit targets this overflows at width 32768 (RGBA).
    let expected_size = (header.width as usize)
        .checked_mul(header.width as usize)
        .and_then(|n| n.checked_mul(pixel_size))
        .ok_or(Error::BadWidth(header.width))?;
    let declared = header.data_size_before_file_compress as usize;
    let max = options.max_output_bytes;
    if expected_size > max || declared > max {
        return Err(Error::OutputTooLarge {
            needed: expected_size.max(declared),
            limit: max,
        });
    }

    let body = &payload[header.header_size()..];
    let file_compress = FileCompress::from_flags(header.flags);
    let data = compress::decompress_limited(body, file_compress, declared)?;
    if data.len() != declared {
        return Err(Error::BadDataLength {
            expected: declared,
            got: data.len(),
        });
    }

    let pixels = if header.is_heightmap() {
        decode_heightmap(&header, &data)?
    } else {
        if header.flags & FLAG_COMPRESSION_QOI != 0 {
            image::decode_qoi(&data, header.width, header.format)?
        } else if header.flags & FLAG_COMPRESSION_PNG != 0 {
            image::decode_png(&data, header.width, header.format)?
        } else {
            if data.len() != expected_size {
                return Err(Error::BadDataLength {
                    expected: expected_size,
                    got: data.len(),
                });
            }
            data
        }
    };

    Ok(DecodedImage {
        format: header.format,
        width: header.width,
        flags: header.flags,
        min_height: header.min_height,
        max_height: header.max_height,
        pixels,
    })
}

fn decode_heightmap(header: &Header, data: &[u8]) -> Result<Vec<u8>> {
    let floats = heightmap::decode_body(data, header.width, header.flags, None)?;
    Ok(heightmap::to_le_bytes(&floats))
}
