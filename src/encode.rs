//! Top-level encoding: `insert_data` for generic images and
//! `insert_heightmap_rf` for `FORMAT_RF` heightmaps.

use crate::compress;
use crate::format::*;
use crate::header::Header;
use crate::heightmap;
use crate::image;
use crate::{Error, Result};

/// Options for heightmap encoding.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    /// Maximum absolute height error for QTQ quantization (finite, `>= 0`;
    /// `0` is lossless). Every decoded sample is within this distance of its
    /// input, up to f32 rounding.
    pub accuracy: f32,
    /// Whether to apply QTQ quadtree compression.
    pub compress_qtq: bool,
    /// File-level compression applied after QTQ/FLATTEN.
    pub file_compress: FileCompress,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            accuracy: 0.02,
            compress_qtq: true,
            file_compress: FileCompress::None,
        }
    }
}

/// Exact integer square root of a pixel count, or an error if `pixels` is not
/// a non-zero perfect square.
fn square_width(pixels: usize) -> Result<u32> {
    let n = pixels as u64;
    let mut w = (n as f64).sqrt() as u64;
    // Correct any floating-point rounding of the estimate.
    while w * w > n {
        w -= 1;
    }
    while (w + 1) * (w + 1) <= n {
        w += 1;
    }
    let width = u32::try_from(w).unwrap_or(u32::MAX);
    if w == 0 || w * w != n {
        return Err(Error::BadWidth(width));
    }
    Ok(width)
}

/// The MResource header stores the width in 16 bits.
fn check_header_width(width: u32) -> Result<()> {
    if width > u32::from(u16::MAX) {
        return Err(Error::Unsupported(format!(
            "width {width} exceeds the 16-bit format limit"
        )));
    }
    Ok(())
}

/// Encode a generic (non-heightmap) image into an MResource payload.
///
/// `data` must be `width*width*format.pixel_size()` bytes, where `width` is
/// inferred from the data length. The width must be a power of two.
pub fn encode(
    data: &[u8],
    format: Format,
    compress: Compress,
    file_compress: FileCompress,
) -> Result<Vec<u8>> {
    if format == Format::Rf {
        return Err(Error::Unsupported(
            "use encode_heightmap for FORMAT_RF".into(),
        ));
    }
    let pixel_size = format.pixel_size();
    if !data.len().is_multiple_of(pixel_size) {
        return Err(Error::BadDataLength {
            expected: data.len() / pixel_size * pixel_size,
            got: data.len(),
        });
    }
    let width = square_width(data.len() / pixel_size)?;
    if !width.is_power_of_two() {
        return Err(Error::BadWidth(width));
    }
    check_header_width(width)?;

    // Godot coerces R8 to L8 when PNG compression is requested.
    let format = if format == Format::R8 && compress == Compress::Png {
        Format::L8
    } else {
        format
    };

    let mut flags = 0u16;
    let data_part = match compress {
        Compress::None => data.to_vec(),
        Compress::Qoi => {
            flags |= FLAG_COMPRESSION_QOI;
            image::encode_qoi(data, width, format)?
        }
        Compress::Png => {
            flags |= FLAG_COMPRESSION_PNG;
            image::encode_png(data, width, format)?
        }
    };

    let data_size_before_file_compress = u32::try_from(data_part.len())
        .map_err(|_| Error::Unsupported("image body exceeds the 32-bit format limit".into()))?;
    let data_part = compress::compress(&data_part, file_compress)?;
    flags |= file_compress.flag();

    let header = Header {
        flags,
        format,
        width,
        data_size_before_file_compress,
        min_height: None,
        max_height: None,
    };
    let mut out = header.serialize();
    out.extend_from_slice(&data_part);
    Ok(out)
}

/// Encode a `FORMAT_RF` heightmap into an MResource payload.
///
/// `data` must be `width*width*4` bytes of little-endian f32 values. The
/// width may be a power of two or a power of two plus one (in which case the
/// trailing edge column/row is dropped, matching the upstream behavior).
pub fn encode_heightmap(data: &[u8], options: &EncodeOptions) -> Result<Vec<u8>> {
    encode_heightmap_f32(&heightmap::from_le_bytes(data)?, options)
}

/// [`encode_heightmap`] for f32 samples: `data` holds `width*width` heights
/// (NaN = hole), with the same width rules.
pub fn encode_heightmap_f32(data: &[f32], options: &EncodeOptions) -> Result<Vec<u8>> {
    let width = square_width(data.len())?;

    // Drop the trailing edge if the width is 2^n + 1.
    let (floats, width) = if width > 2 && (width - 1).is_power_of_two() {
        let new_width = width - 1;
        let floats: Vec<f32> = data
            .chunks_exact(width as usize)
            .take(new_width as usize)
            .flat_map(|row| &row[..new_width as usize])
            .copied()
            .collect();
        (std::borrow::Cow::Owned(floats), new_width)
    } else if width.is_power_of_two() {
        (std::borrow::Cow::Borrowed(data), width)
    } else {
        return Err(Error::BadWidth(width));
    };
    check_header_width(width)?;

    // Unlike upstream, min/max cover every pixel (upstream seeds from a byte
    // and skips pixel 0).
    let encoded = heightmap::encode_body(&floats, width, options.accuracy, options.compress_qtq)?;
    let flags = FLAG_IS_HEIGHT_MAP | encoded.flags | options.file_compress.flag();

    let data_size_before_file_compress = u32::try_from(encoded.body.len())
        .map_err(|_| Error::Unsupported("heightmap body exceeds the 32-bit format limit".into()))?;
    let data_part = compress::compress(&encoded.body, options.file_compress)?;

    let header = Header {
        flags,
        format: Format::Rf,
        width,
        data_size_before_file_compress,
        min_height: Some(encoded.min),
        max_height: Some(encoded.max),
    };
    let mut out = header.serialize();
    out.extend_from_slice(&data_part);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_width_is_exact() {
        assert_eq!(square_width(1).unwrap(), 1);
        assert_eq!(square_width(16 * 16).unwrap(), 16);
        assert!(square_width(0).is_err());
        assert!(square_width(15).is_err());
        let big = (1usize << 26) - 1;
        assert_eq!(square_width(big * big).unwrap(), big as u32);
        assert!(square_width(big * big + 1).is_err());
    }
}
