//! Image attachments referenced from a prompt.
//!
//! A prompt can name image files by path (typed, dragged into the terminal, or
//! written as `@path`). Detection is deliberately strict so ordinary prose is
//! never mistaken for an attachment: a token counts only when it has an image
//! extension, names an existing file, and the file's leading bytes match a
//! supported format. The prompt text itself is left untouched; the image rides
//! alongside it.

use llm::ImageData;
use std::path::{Path, PathBuf};
use tools::image::{MAX_FILE_BYTES, animation_note, prepare};

const MAX_IMAGES: usize = 8;
const EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp"];

/// Images found in a prompt, plus problems worth surfacing to the user.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use image::ImageFormat;
    use std::io::Cursor;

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
        let animated = |width: u32| {
            let mut bytes = Vec::new();
            let mut encoder = GifEncoder::new(&mut bytes);
            for _ in 0..2 {
                encoder
                    .encode_frame(image::Frame::new(image::RgbaImage::new(width, 8)))
                    .unwrap();
            }
            drop(encoder);
            bytes
        };
        std::fs::write(dir.path().join("big.gif"), animated(3000)).unwrap();
        std::fs::write(dir.path().join("small.gif"), animated(4)).unwrap();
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
