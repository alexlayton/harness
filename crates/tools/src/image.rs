//! Image detection and preparation shared by every path that hands an image
//! to a model (prompt attachments and tool results).
//!
//! Detection trusts file contents, never the extension, and preparation keeps
//! images inside limits providers accept.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::ImageFormat;
use llm::ImageData;
use std::io::Cursor;

/// Longest edge sent to a provider. Larger images cost tokens without adding
/// legible detail and some providers reject them.
const MAX_EDGE: u32 = 2000;
/// Base64 budget per image, under the smallest common provider limit (5 MB).
const MAX_BASE64_BYTES: usize = 4_500_000;
/// Refuse to read pathological files into memory.
pub const MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;

/// [`prepare`] for base64 input (for example an MCP image block).
pub fn prepare_base64(data: &str) -> Result<Option<ImageData>, String> {
    if data.len() as u64 > MAX_FILE_BYTES.div_ceil(3) * 4 {
        return Err("image is too large".into());
    }
    let bytes = STANDARD
        .decode(data.trim())
        .map_err(|error| format!("invalid base64: {error}"))?;
    prepare(bytes)
}

/// True when the leading bytes are a supported image format.
pub fn is_image(bytes: &[u8]) -> bool {
    sniff(bytes).is_some()
}

/// Identify a supported format from magic bytes, ignoring the extension.
fn sniff(bytes: &[u8]) -> Option<(ImageFormat, &'static str)> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some((ImageFormat::Png, "image/png"))
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some((ImageFormat::Jpeg, "image/jpeg"))
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some((ImageFormat::Gif, "image/gif"))
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some((ImageFormat::WebP, "image/webp"))
    } else {
        None
    }
}

/// True when the bytes are an animated GIF, WebP, or APNG.
fn is_animated(bytes: &[u8], format: ImageFormat) -> bool {
    use image::AnimationDecoder;
    let cursor = Cursor::new(bytes);
    match format {
        ImageFormat::Gif => image::codecs::gif::GifDecoder::new(cursor)
            .map(|decoder| decoder.into_frames().take(2).count() > 1)
            .unwrap_or(false),
        ImageFormat::WebP => image::codecs::webp::WebPDecoder::new(cursor)
            .map(|decoder| decoder.has_animation())
            .unwrap_or(false),
        ImageFormat::Png => image::codecs::png::PngDecoder::new(cursor)
            .map(|decoder| decoder.is_apng().unwrap_or(false))
            .unwrap_or(false),
        _ => false,
    }
}

/// A note for the user when preparing `original` flattened an animation.
///
/// Shrinking re-encodes as a still PNG or JPEG, which keeps only the first
/// frame; sending that silently would make the model answer about a different
/// picture than the one the user has. Unchanged bytes keep their animation.
pub fn animation_note(original: &[u8], prepared: &ImageData) -> Option<&'static str> {
    let (format, media_type) = sniff(original)?;
    (prepared.media_type != media_type && is_animated(original, format))
        .then_some("animation reduced to its first frame to fit the size limits")
}

/// Encode bytes as an attachment, shrinking when over the dimension or size
/// budget. Unchanged bytes are sent as-is so small images are never
/// re-encoded lossily.
pub fn prepare(bytes: Vec<u8>) -> Result<Option<ImageData>, String> {
    let Some((format, media_type)) = sniff(&bytes) else {
        return Ok(None);
    };
    let fits = |len: usize| len.div_ceil(3) * 4 <= MAX_BASE64_BYTES;
    let decoded = image::load_from_memory_with_format(&bytes, format)
        .map_err(|error| format!("could not decode image: {error}"))?;
    if decoded.width().max(decoded.height()) <= MAX_EDGE && fits(bytes.len()) {
        return Ok(Some(ImageData {
            media_type: media_type.to_owned(),
            data: STANDARD.encode(&bytes),
            description: None,
        }));
    }
    let mut current = if decoded.width().max(decoded.height()) > MAX_EDGE {
        decoded.resize(MAX_EDGE, MAX_EDGE, image::imageops::FilterType::Lanczos3)
    } else {
        decoded
    };
    loop {
        // PNG keeps screenshots crisp; fall back to JPEG when it is too big.
        let mut png = Cursor::new(Vec::new());
        current
            .write_to(&mut png, ImageFormat::Png)
            .map_err(|error| format!("could not encode image: {error}"))?;
        if fits(png.get_ref().len()) {
            return Ok(Some(ImageData {
                media_type: "image/png".into(),
                data: STANDARD.encode(png.get_ref()),
                description: None,
            }));
        }
        let mut jpeg = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(current.to_rgb8())
            .write_to(&mut jpeg, ImageFormat::Jpeg)
            .map_err(|error| format!("could not encode image: {error}"))?;
        if fits(jpeg.get_ref().len()) {
            return Ok(Some(ImageData {
                media_type: "image/jpeg".into(),
                data: STANDARD.encode(jpeg.get_ref()),
                description: None,
            }));
        }
        let (width, height) = (current.width() * 3 / 4, current.height() * 3 / 4);
        if width < 16 || height < 16 {
            return Err("image is too large to shrink under the size limit".into());
        }
        current = current.resize(width, height, image::imageops::FilterType::Triangle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(width, height)
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    #[test]
    fn small_images_pass_through_untouched() {
        let bytes = png(4, 4);
        let image = prepare(bytes.clone()).unwrap().unwrap();
        assert_eq!(image.media_type, "image/png");
        assert_eq!(STANDARD.decode(&image.data).unwrap(), bytes);
    }

    #[test]
    fn large_images_are_shrunk() {
        let image = prepare(png(3000, 1500)).unwrap().unwrap();
        let decoded = image::load_from_memory(&STANDARD.decode(&image.data).unwrap()).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (2000, 1000));
    }

    #[test]
    fn flattening_an_animation_is_noted() {
        use image::codecs::gif::GifEncoder;
        let mut gif = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut gif);
            for _ in 0..2 {
                encoder
                    .encode_frame(image::Frame::new(image::RgbaImage::new(3000, 8)))
                    .unwrap();
            }
        }
        let flattened = prepare(gif.clone()).unwrap().unwrap();
        assert!(animation_note(&gif, &flattened).is_some());
        let still = png(3000, 8);
        let resized = prepare(still.clone()).unwrap().unwrap();
        assert!(animation_note(&still, &resized).is_none());
    }

    #[test]
    fn non_images_are_not_images() {
        assert!(prepare(b"hello".to_vec()).unwrap().is_none());
        assert!(!is_image(b"hello"));
    }
}
