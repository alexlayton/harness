//! Image attachments referenced from a prompt.
//!
//! A prompt can name image files by path (typed, dragged into the terminal, or
//! written as `@path`). Detection is deliberately strict so ordinary prose is
//! never mistaken for an attachment: a token counts only when it has an image
//! extension, names an existing file, and the file's leading bytes match a
//! supported format. The prompt text itself is left untouched; the image rides
//! alongside it.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::ImageFormat;
use llm::ImageData;
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Longest edge sent to a provider. Larger images cost tokens without adding
/// legible detail and some providers reject them.
const MAX_EDGE: u32 = 2000;
/// Base64 budget per image, under the smallest common provider limit (5 MB).
const MAX_BASE64_BYTES: usize = 4_500_000;
/// Refuse to read pathological files into memory.
const MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;
const MAX_IMAGES: usize = 8;
const EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp"];

/// Images found in a prompt, plus problems worth surfacing to the user.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PromptImages {
    /// Attachments in prompt order, de-duplicated by path.
    pub images: Vec<ImageData>,
    /// Display paths for each image, parallel to `images`.
    pub paths: Vec<String>,
    /// Non-fatal problems, such as an unreadable or corrupt image.
    pub warnings: Vec<String>,
}

/// Split a prompt into path-like candidates. Handles `'quoted'`, `"quoted"`,
/// backslash-escaped spaces (as terminals paste dragged files), and a leading
/// `@`.
fn candidates(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut chars = text.chars().peekable();
    let flush = |current: &mut String, out: &mut Vec<String>| {
        if !current.is_empty() {
            out.push(std::mem::take(current));
        }
    };
    while let Some(c) = chars.next() {
        match (c, quote) {
            ('\\', None) if chars.peek().is_some_and(|n| *n == ' ') => {
                current.push(' ');
                chars.next();
            }
            ('\'' | '"', None) if current.is_empty() => quote = Some(c),
            (c, Some(q)) if c == q => {
                quote = None;
                flush(&mut current, &mut out);
            }
            (c, None) if c.is_whitespace() => flush(&mut current, &mut out),
            (c, _) => current.push(c),
        }
    }
    flush(&mut current, &mut out);
    out
}

fn has_image_extension(token: &str) -> bool {
    Path::new(token)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            EXTENSIONS
                .iter()
                .any(|known| ext.eq_ignore_ascii_case(known))
        })
}

fn resolve(token: &str, root: &Path) -> PathBuf {
    let token = token.strip_prefix('@').unwrap_or(token);
    let token = token.strip_prefix("file://").unwrap_or(token);
    let path = match token.strip_prefix("~/") {
        Some(rest) => std::env::var_os("HOME")
            .map(|home| PathBuf::from(home).join(rest))
            .unwrap_or_else(|| PathBuf::from(token)),
        None => PathBuf::from(token),
    };
    if path.is_absolute() {
        path
    } else {
        root.join(path)
    }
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
fn animation_note(original: &[u8], prepared: &ImageData) -> Option<&'static str> {
    let (format, media_type) = sniff(original)?;
    (prepared.media_type != media_type && is_animated(original, format))
        .then_some("animation reduced to its first frame to fit the size limits")
}

/// Encode bytes as an attachment, shrinking when over the dimension or size
/// budget. Unchanged bytes are sent as-is so small images are never
/// re-encoded lossily.
fn prepare(bytes: Vec<u8>) -> Result<Option<ImageData>, String> {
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

/// Find and load every image the prompt refers to. `root` anchors relative
/// paths.
pub fn extract_prompt_images(text: &str, root: &Path) -> PromptImages {
    let mut found = PromptImages::default();
    let mut seen = Vec::<PathBuf>::new();
    for token in candidates(text) {
        if !has_image_extension(&token) {
            continue;
        }
        let path = resolve(&token, root);
        if seen.contains(&path) {
            continue;
        }
        let Ok(metadata) = std::fs::metadata(&path) else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        seen.push(path.clone());
        if found.images.len() >= MAX_IMAGES {
            found.warnings.push(format!(
                "ignored {}: at most {MAX_IMAGES} images per prompt",
                path.display()
            ));
            continue;
        }
        if metadata.len() > MAX_FILE_BYTES {
            found
                .warnings
                .push(format!("ignored {}: file is too large", path.display()));
            continue;
        }
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                found
                    .warnings
                    .push(format!("could not read {}: {error}", path.display()));
                continue;
            }
        };
        let original = bytes.clone();
        match prepare(bytes) {
            Ok(Some(image)) => {
                if let Some(note) = animation_note(&original, &image) {
                    found.warnings.push(format!("{}: {note}", path.display()));
                }
                found.images.push(image);
                found.paths.push(path.display().to_string());
            }
            // Extension said image but the bytes disagree: plain text path.
            Ok(None) => {}
            Err(error) => found.warnings.push(format!("{}: {error}", path.display())),
        }
    }
    found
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
    fn tokenizes_quotes_escapes_and_mentions() {
        assert_eq!(
            candidates(r#"look at @a.png 'my shot.png' "b c.jpg" d\ e.gif"#),
            ["look", "at", "@a.png", "my shot.png", "b c.jpg", "d e.gif"]
        );
    }

    #[test]
    fn attaches_real_images_and_ignores_lookalikes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("shot.png"), png(4, 4)).unwrap();
        std::fs::write(dir.path().join("fake.png"), b"not an image").unwrap();
        let found = extract_prompt_images(
            "see shot.png and fake.png and missing.png and shot.png",
            dir.path(),
        );
        assert_eq!(found.images.len(), 1);
        assert_eq!(found.images[0].media_type, "image/png");
        assert!(found.warnings.is_empty());
    }

    #[test]
    fn flattening_an_animation_is_reported() {
        use image::codecs::gif::GifEncoder;
        let dir = tempfile::tempdir().unwrap();
        let mut gif = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut gif);
            for _ in 0..2 {
                let frame = image::Frame::new(image::RgbaImage::new(3000, 8));
                encoder.encode_frame(frame).unwrap();
            }
        }
        std::fs::write(dir.path().join("big.gif"), &gif).unwrap();
        std::fs::write(dir.path().join("small.gif"), {
            let mut small = Vec::new();
            let mut encoder = GifEncoder::new(&mut small);
            for _ in 0..2 {
                encoder
                    .encode_frame(image::Frame::new(image::RgbaImage::new(4, 4)))
                    .unwrap();
            }
            drop(encoder);
            small
        })
        .unwrap();
        let found = extract_prompt_images("big.gif small.gif", dir.path());
        assert_eq!(found.images.len(), 2);
        // Only the oversized one had to be flattened; the small one stays a GIF.
        assert_eq!(found.warnings.len(), 1);
        assert!(found.warnings[0].contains("big.gif"));
        assert_eq!(found.images[1].media_type, "image/gif");
    }

    #[test]
    fn extension_is_not_trusted() {
        let dir = tempfile::tempdir().unwrap();
        // PNG bytes behind a .jpg name are still sent as PNG.
        std::fs::write(dir.path().join("a.jpg"), png(2, 2)).unwrap();
        let found = extract_prompt_images("a.jpg", dir.path());
        assert_eq!(found.images[0].media_type, "image/png");
    }

    #[test]
    fn large_images_are_shrunk() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("big.png"), png(3000, 1500)).unwrap();
        let found = extract_prompt_images("@big.png", dir.path());
        let bytes = STANDARD.decode(&found.images[0].data).unwrap();
        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (2000, 1000));
    }
}
