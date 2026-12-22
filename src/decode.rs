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
    /// Stored width (power of two). If `expand_two_plus_one` was requested,
    /// `pixels` has `(width+1)^2` pixels instead.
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

    /// Deprecated name of [`DecodedImage::to_f32_vec`]; it returns a copy,
    /// not a slice.
    #[deprecated(since = "0.2.0", note = "renamed to `to_f32_vec`")]
    pub fn as_f32_slice(&self) -> Result<Vec<f32>> {
        self.to_f32_vec()
    }
}

/// Decode an MResource payload.
///
/// If `expand_two_plus_one` is true, the trailing edge column/row is
/// duplicated so the output has `(width+1)^2` pixels, matching Godot's
/// `get_data(name, true)` / `get_heightmap_rf(true)` behavior.
pub fn decode(payload: &[u8], expand_two_plus_one: bool) -> Result<DecodedImage> {
    let header = Header::parse(payload)?;
    header.validate()?;
    let body = &payload[header.header_size()..];
    let file_compress = FileCompress::from_flags(header.flags);
    let declared = header.data_size_before_file_compress as usize;
    let data = compress::decompress_limited(body, file_compress, declared)?;
    if data.len() != declared {
        return Err(Error::BadDataLength {
            expected: declared,
            got: data.len(),
        });
    }

    let pixel_size = header.format.pixel_size();
    let expected_size = (header.width * header.width) as usize * pixel_size;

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

    let pixels = if expand_two_plus_one {
        add_empty_pixels_to_right_bottom(&pixels, pixel_size, header.width)?
    } else {
        pixels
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
    let floats = heightmap::decode_body(data, header.width, header.flags)?;
    Ok(heightmap::to_le_bytes(&floats))
}
/// Duplicate the trailing edge column/row, matching Godot's
/// `add_empty_pixels_to_right_bottom`.
fn add_empty_pixels_to_right_bottom(data: &[u8], pixel_size: usize, width: u32) -> Result<Vec<u8>> {
    let expected = (width * width) as usize * pixel_size;
    if data.len() != expected {
        return Err(Error::BadDataLength {
            expected,
            got: data.len(),
        });
    }
    let new_width = width + 1;
    let mut out = vec![0u8; (new_width * new_width) as usize * pixel_size];
    for y in 0..width {
        let old_index = (y * width) as usize * pixel_size;
        let new_index = (y * new_width) as usize * pixel_size;
        out[new_index..new_index + width as usize * pixel_size]
            .copy_from_slice(&data[old_index..old_index + width as usize * pixel_size]);
        // Right edge pixel.
        let old_end = old_index + (width as usize - 1) * pixel_size;
        let new_end = new_index + (new_width as usize - 1) * pixel_size;
        out[new_end..new_end + pixel_size].copy_from_slice(&data[old_end..old_end + pixel_size]);
    }
    // Bottom row.
    let old_last_row = ((width - 1) * width) as usize * pixel_size;
    let new_last_row = ((new_width - 1) * new_width) as usize * pixel_size;
    out[new_last_row..new_last_row + width as usize * pixel_size]
        .copy_from_slice(&data[old_last_row..old_last_row + width as usize * pixel_size]);
    // Bottom-right corner.
    let old_last = ((width - 1) + (width - 1) * width) as usize * pixel_size;
    let new_last = ((new_width - 1) + (new_width - 1) * new_width) as usize * pixel_size;
    out[new_last..new_last + pixel_size].copy_from_slice(&data[old_last..old_last + pixel_size]);
    Ok(out)
}
