//! QOI and PNG codec wrappers for generic (non-heightmap) images.

use crate::format::Format;
use crate::{Error, Result};

/// Encode raw pixels as QOI. Only `Rgb8` and `Rgba8` are supported.
pub fn encode_qoi(data: &[u8], width: u32, format: Format) -> Result<Vec<u8>> {
    if format.qoi_channels().is_none() {
        return Err(Error::Unsupported(format!(
            "QOI does not support {format:?}"
        )));
    }
    qoi::Encoder::new(data, width, width)
        .map_err(|e| Error::Image(e.to_string()))?
        .with_colorspace(qoi::ColorSpace::Linear) // colorspace = 1 in the C code
        .encode_to_vec()
        .map_err(|e| Error::Image(e.to_string()))
}

/// Decode a QOI payload back into raw pixels, verifying that the embedded
/// width, height, and channel count match the outer header.
pub fn decode_qoi(data: &[u8], width: u32, format: Format) -> Result<Vec<u8>> {
    let expected_channels = format
        .qoi_channels()
        .ok_or_else(|| Error::Unsupported(format!("QOI does not support {format:?}")))?;
    let (header, pixels) = qoi::decode_to_vec(data).map_err(|e| Error::Image(e.to_string()))?;
    if header.width != width || header.height != width {
        return Err(Error::Image(format!(
            "QOI dimensions {}x{} do not match expected {width}",
            header.width, header.height
        )));
    }
    let channels = match header.channels {
        qoi::Channels::Rgb => 3,
        qoi::Channels::Rgba => 4,
    };
    if channels != expected_channels {
        return Err(Error::Image(format!(
            "QOI channels {channels} do not match expected {expected_channels}"
        )));
    }
    let expected_size = (width as usize)
        .checked_mul(width as usize)
        .and_then(|n| n.checked_mul(channels as usize))
        .ok_or_else(|| Error::Image("QOI size overflow".into()))?;
    if pixels.len() != expected_size {
        return Err(Error::BadDataLength {
            expected: expected_size,
            got: pixels.len(),
        });
    }
    Ok(pixels)
}

/// Encode raw pixels as PNG. Supports `Rgb8`, `Rgba8`, and `L8`.
pub fn encode_png(data: &[u8], width: u32, format: Format) -> Result<Vec<u8>> {
    if !format.supports_png() {
        return Err(Error::Unsupported(format!(
            "PNG does not support {format:?}"
        )));
    }
    let (color_type, bit_depth) = match format {
        Format::L8 => (png::ColorType::Grayscale, png::BitDepth::Eight),
        Format::Rgb8 => (png::ColorType::Rgb, png::BitDepth::Eight),
        Format::Rgba8 => (png::ColorType::Rgba, png::BitDepth::Eight),
        _ => unreachable!(),
    };
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, width);
        encoder.set_color(color_type);
        encoder.set_depth(bit_depth);
        let mut writer = encoder
            .write_header()
            .map_err(|e| Error::Image(e.to_string()))?;
        writer
            .write_image_data(data)
            .map_err(|e| Error::Image(e.to_string()))?;
    }
    Ok(out)
}

/// Decode a PNG payload back into raw pixels, verifying that the embedded
/// dimensions match the outer header.
pub fn decode_png(data: &[u8], width: u32, format: Format) -> Result<Vec<u8>> {
    let decoder = png::Decoder::new(data);
    let mut reader = decoder
        .read_info()
        .map_err(|e| Error::Image(e.to_string()))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| Error::Image(e.to_string()))?;
    let bytes = &buf[..info.buffer_size()];

    if info.width != width || info.height != width {
        return Err(Error::Image(format!(
            "PNG dimensions {}x{} do not match expected {width}",
            info.width, info.height
        )));
    }

    // Godot's Image::load_png_from_buffer returns data in the image's own
    // format. We need to match the expected pixel layout.
    let expected_color = match format {
        Format::L8 => png::ColorType::Grayscale,
        Format::Rgb8 => png::ColorType::Rgb,
        Format::Rgba8 => png::ColorType::Rgba,
        _ => return Err(Error::Unsupported(format!("PNG decode for {format:?}"))),
    };
    if info.color_type != expected_color || info.bit_depth != png::BitDepth::Eight {
        return Err(Error::Image(format!(
            "PNG format mismatch: expected {expected_color:?}/8-bit, got {:?}/{:?}",
            info.color_type, info.bit_depth
        )));
    }
    let expected_size = (width as usize)
        .checked_mul(width as usize)
        .and_then(|n| n.checked_mul(format.pixel_size()))
        .ok_or_else(|| Error::Image("PNG size overflow".into()))?;
    if bytes.len() != expected_size {
        return Err(Error::BadDataLength {
            expected: expected_size,
            got: bytes.len(),
        });
    }
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pixels(width: u32, channels: usize) -> Vec<u8> {
        (0..(width * width) as usize * channels)
            .map(|i| (i % 256) as u8)
            .collect()
    }

    #[test]
    fn qoi_geometry_mismatch_rejected() {
        let data = make_pixels(16, 4);
        let qoi = encode_qoi(&data, 16, Format::Rgba8).unwrap();
        assert!(decode_qoi(&qoi, 32, Format::Rgba8).is_err());
        assert!(decode_qoi(&qoi, 16, Format::Rgb8).is_err());
    }

    #[test]
    fn png_geometry_mismatch_rejected() {
        let data = make_pixels(16, 4);
        let png = encode_png(&data, 16, Format::Rgba8).unwrap();
        assert!(decode_png(&png, 32, Format::Rgba8).is_err());
    }
}
