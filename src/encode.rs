//! Top-level encoding: `insert_data` for generic images and
//! `insert_heightmap_rf` for `FORMAT_RF` heightmaps.

use crate::compress;
use crate::flatten;
use crate::format::*;
use crate::header::Header;
use crate::image;
use crate::qtq;
use crate::{Error, Result};

/// Options for heightmap encoding.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    /// Maximum allowed height error for QTQ quantization.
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
    let pixel_amount = data.len() / pixel_size;
    let width = (pixel_amount as f64).sqrt() as u32;
    if width == 0 || width * width != pixel_amount as u32 {
        return Err(Error::BadWidth(width));
    }
    if !width.is_power_of_two() {
        return Err(Error::BadWidth(width));
    }
    if width > u16::MAX as u32 {
        return Err(Error::Unsupported(format!(
            "width {width} exceeds the 16-bit format limit"
        )));
    }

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
    const PIXEL_SIZE: usize = 4;
    if !data.len().is_multiple_of(PIXEL_SIZE) {
        return Err(Error::BadDataLength {
            expected: data.len() / PIXEL_SIZE * PIXEL_SIZE,
            got: data.len(),
        });
    }
    let pixel_amount = data.len() / PIXEL_SIZE;
    let mut width = (pixel_amount as f64).sqrt() as u32;
    if width == 0 || width * width != pixel_amount as u32 {
        return Err(Error::BadWidth(width));
    }

    // Drop the trailing edge if the width is 2^n + 1.
    let final_data: Vec<f32>;
    if width > 2 && (width - 1).is_power_of_two() {
        let new_width = width - 1;
        let mut floats = Vec::with_capacity((new_width * new_width) as usize);
        for row in 0..new_width {
            let start = (row * width) as usize;
            let end = start + new_width as usize;
            for i in start..end {
                let offset = i * PIXEL_SIZE;
                floats.push(f32::from_le_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]));
            }
        }
        final_data = floats;
        width = new_width;
    } else if width.is_power_of_two() {
        final_data = data
            .as_chunks::<PIXEL_SIZE>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
    } else {
        return Err(Error::BadWidth(width));
    }

    // Compute min/max over all pixels (the upstream code has a bug that seeds
    // from a byte and skips pixel 0; we compute the correct values).
    let mut min_height = f32::INFINITY;
    let mut max_height = f32::NEG_INFINITY;
    for &v in &final_data {
        if v.is_nan() {
            continue;
        }
        if v.is_infinite() {
            return Err(Error::NonFiniteHeight(
                "heightmap contains an infinite sample".into(),
            ));
        }
        if v < min_height {
            min_height = v;
        }
        if v > max_height {
            max_height = v;
        }
    }
    if min_height > max_height {
        // All holes.
        min_height = f32::NAN;
        max_height = f32::NAN;
    }

    let mut flags = FLAG_IS_HEIGHT_MAP;
    let mut data_part = Vec::new();

    if options.compress_qtq {
        let mut working = final_data.clone();
        if max_height - min_height > FLATTEN_MIN_HEIGHT_DIFF {
            flags |= FLAG_FLATTEN_OLS;
            let devision = flatten::devision_for_width(width)?;
            let flatten_header = flatten::flatten_ols(&mut working, width, devision)?;
            data_part.extend_from_slice(&flatten_header);
        }
        flags |= FLAG_COMPRESSION_QTQ;
        let qtq_data = qtq::compress_qtq(&working, width, options.accuracy)?;
        data_part.extend_from_slice(&qtq_data);
    } else {
        for v in &final_data {
            data_part.extend_from_slice(&v.to_le_bytes());
        }
    }

    let data_size_before_file_compress = u32::try_from(data_part.len())
        .map_err(|_| Error::Unsupported("heightmap body exceeds the 32-bit format limit".into()))?;
    let data_part = compress::compress(&data_part, options.file_compress)?;
    flags |= options.file_compress.flag();

    let header = Header {
        flags,
        format: Format::Rf,
        width,
        data_size_before_file_compress,
        min_height: Some(min_height),
        max_height: Some(max_height),
    };
    let mut out = header.serialize();
    out.extend_from_slice(&data_part);
    Ok(out)
}
