//! Pure-Rust synthetic code, terminal, TUI, and Latin line image renderer.
//!
//! Zero Python, zero `unsafe`: uses `fontdue` for TTF/OTF monospace fonts
//! (`JetBrains Mono`, `Source Code Pro`, `DejaVu Sans Mono`, `Liberation Mono`,
//! `Noto Sans Mono`, `Courier New`) with an embedded deterministic bitmap
//! fallback so offline CI tests never depend on host fonts.

use crate::error::{CookbookError, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

/// Canonical input height for `PleIAs/Pleias-OCR` `rec_base`.
pub const LINE_HEIGHT: usize = 64;

/// Grayscale line image (`height == 64`, `pixels.len() == height * width`).
#[derive(Debug, Clone)]
pub struct LineImage {
    /// Grayscale pixel intensities in `0..=255` (0 = black, 255 = white).
    pub pixels: Vec<u8>,
    /// Line width in pixels.
    pub width: usize,
    /// Line height in pixels (always `64`).
    pub height: usize,
}

impl LineImage {
    /// Detect dark-background crops using the exact percentile heuristic from `pleias_ocr/rec.py`.
    #[must_use]
    pub fn is_dark_crop(&self) -> bool {
        if self.pixels.len() <= 1 {
            return false;
        }
        let mut hist = [0usize; 256];
        for &p in &self.pixels {
            hist[usize::from(p)] += 1;
        }
        let mut cum = [0usize; 256];
        let mut acc = 0usize;
        for i in 0..256 {
            acc += hist[i];
            cum[i] = acc;
        }
        let n = (self.pixels.len() - 1) as f64;
        let find_q = |q: f64| -> i32 {
            let target = (q * n + 1e-9).ceil() as usize;
            cum.iter().position(|&c| c >= target).unwrap_or(255) as i32
        };
        let lo = find_q(0.02);
        let med = find_q(0.50);
        let hi = find_q(0.98);
        (hi - med) > 2 * (med - lo) + 8
    }

    /// Normalize into `[64, w_pad]` FP32 tensor in `[0.0, 1.0]` (`1.0 - gray/255.0`),
    /// automatically inverting dark-mode terminal crops to match `rec_base` polarity.
    ///
    /// Returns `(tensor, width, w_pad)`.
    #[must_use]
    pub fn to_model_input(&self, auto_invert_dark: bool) -> (Vec<f32>, usize, usize) {
        let invert = auto_invert_dark && self.is_dark_crop();
        let w = self.width.max(4);
        let w_pad = w.div_ceil(4) * 4;
        let mut out = vec![0.0_f32; LINE_HEIGHT * w_pad];
        let max_rows = self
            .pixels
            .len()
            .checked_div(self.width)
            .map_or(0, |r| self.height.min(LINE_HEIGHT).min(r));
        for y in 0..max_rows {
            for x in 0..self.width.min(w) {
                let raw = self.pixels[y * self.width + x];
                let g = if invert { 255 - raw } else { raw };
                out[y * w_pad + x] = 1.0 - f32::from(g) / 255.0;
            }
        }
        (out, w, w_pad)
    }

    /// Save grayscale line image as a PNG file.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path.as_ref())?;
        let w = BufWriter::new(file);
        let mut encoder = png::Encoder::new(w, self.width as u32, self.height as u32);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| CookbookError::Io(std::io::Error::other(e.to_string())))?;
        writer
            .write_image_data(&self.pixels)
            .map_err(|e| CookbookError::Io(std::io::Error::other(e.to_string())))?;
        Ok(())
    }

    /// Load a PNG image and segment it into one or more height-64 `LineImage` crops
    /// using horizontal ink-projection profiling (supports multi-line terminal/IDE screenshots).
    pub fn load_png_multiline(path: impl AsRef<Path>) -> Result<Vec<Self>> {
        let (gray, w, h) = decode_png_gray(path.as_ref())?;
        Ok(segment_lines(&gray, w, h))
    }

    /// Load a PNG image and resize/pad to height `64` grayscale.
    /// Returns `(LineImage, original_height)` via `load_png_with_meta`, or `LineImage` here.
    pub fn load_png(path: impl AsRef<Path>) -> Result<Self> {
        let (img, _) = Self::load_png_with_orig_height(path)?;
        Ok(img)
    }

    /// Load a PNG image resized to height `64`, also returning the original pixel height.
    pub fn load_png_with_orig_height(path: impl AsRef<Path>) -> Result<(Self, usize)> {
        let (gray, w, h) = decode_png_gray(path.as_ref())?;
        if h == LINE_HEIGHT {
            return Ok((
                Self {
                    pixels: gray,
                    width: w,
                    height: LINE_HEIGHT,
                },
                h,
            ));
        }
        let new_w = ((w as f32 * LINE_HEIGHT as f32) / h.max(1) as f32)
            .round()
            .clamp(8.0, 4096.0) as usize;
        let resized = resize_line(&gray, w, h, new_w, LINE_HEIGHT);
        Ok((resized, h))
    }
}

const MAX_PNG_DIM: usize = 16_384;
const MAX_PNG_PIXELS: usize = 64_000_000;
const MAX_PNG_BYTES: usize = 64 * 1024 * 1024;

fn decode_png_gray(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let file = File::open(path).map_err(|e| {
        CookbookError::invalid_format(format!("failed to open image `{}`: {e}", path.display()))
    })?;
    let limits = png::Limits {
        bytes: MAX_PNG_BYTES,
    };
    let mut decoder = png::Decoder::new_with_limits(file, limits);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| {
        CookbookError::invalid_format(format!(
            "failed to decode PNG `{}` (only PNG images are supported): {e}",
            path.display()
        ))
    })?;
    let info_hdr = reader.info();
    let w = info_hdr.width as usize;
    let h = info_hdr.height as usize;
    if w == 0
        || h == 0
        || w > MAX_PNG_DIM
        || h > MAX_PNG_DIM
        || w.checked_mul(h).map_or(true, |n| n > MAX_PNG_PIXELS)
    {
        return Err(CookbookError::invalid_format(format!(
            "PNG `{}` dimensions {w}x{h} exceed safety limits ({MAX_PNG_DIM}px / {MAX_PNG_PIXELS}px^2)",
            path.display()
        )));
    }
    let out_size = reader.output_buffer_size();
    if out_size > MAX_PNG_BYTES {
        return Err(CookbookError::invalid_format(format!(
            "PNG `{}` decoded buffer ({out_size} bytes) exceeds limit ({MAX_PNG_BYTES})",
            path.display()
        )));
    }
    let mut buf = vec![0u8; out_size];
    let info = reader.next_frame(&mut buf).map_err(|e| {
        CookbookError::invalid_format(format!(
            "failed to read PNG frame `{}`: {e}",
            path.display()
        ))
    })?;
    let raw = &buf[..info.buffer_size()];
    let gray = convert_pixels_to_gray(
        raw,
        info.width as usize,
        info.height as usize,
        info.color_type,
    )?;
    Ok((gray, info.width as usize, info.height as usize))
}

fn convert_pixels_to_gray(
    raw: &[u8],
    w: usize,
    h: usize,
    color_type: png::ColorType,
) -> Result<Vec<u8>> {
    let n = w
        .checked_mul(h)
        .ok_or_else(|| CookbookError::invalid_format("PNG dimensions overflow".to_string()))?;
    let mut gray = vec![255u8; n];
    let need = |ch: usize| -> Result<()> {
        let req = n
            .checked_mul(ch)
            .ok_or_else(|| CookbookError::invalid_format("PNG buffer size overflow".to_string()))?;
        if raw.len() < req {
            return Err(CookbookError::invalid_format(format!(
                "PNG frame buffer ({} B) shorter than required {req} B",
                raw.len()
            )));
        }
        Ok(())
    };
    match color_type {
        png::ColorType::Grayscale => {
            need(1)?;
            gray.copy_from_slice(&raw[..n]);
        }
        png::ColorType::GrayscaleAlpha => {
            need(2)?;
            for (i, dst) in gray.iter_mut().enumerate() {
                let g = f32::from(raw[i * 2]);
                let a = f32::from(raw[i * 2 + 1]) / 255.0;
                *dst = (255.0 * (1.0 - a) + g * a).clamp(0.0, 255.0) as u8;
            }
        }
        png::ColorType::Rgb => {
            need(3)?;
            for (i, dst) in gray.iter_mut().enumerate() {
                let luma = 0.299 * f32::from(raw[i * 3])
                    + 0.587 * f32::from(raw[i * 3 + 1])
                    + 0.114 * f32::from(raw[i * 3 + 2]);
                *dst = luma.clamp(0.0, 255.0) as u8;
            }
        }
        png::ColorType::Rgba => {
            need(4)?;
            for (i, dst) in gray.iter_mut().enumerate() {
                let luma = 0.299 * f32::from(raw[i * 4])
                    + 0.587 * f32::from(raw[i * 4 + 1])
                    + 0.114 * f32::from(raw[i * 4 + 2]);
                let a = f32::from(raw[i * 4 + 3]) / 255.0;
                *dst = (255.0 * (1.0 - a) + luma * a).clamp(0.0, 255.0) as u8;
            }
        }
        other @ png::ColorType::Indexed => {
            return Err(CookbookError::invalid_format(format!(
                "unexpected PNG color type after EXPAND: {other:?}"
            )));
        }
    }
    Ok(gray)
}

/// Segment a multi-line grayscale screenshot (light or dark background) into
/// individual height-64 `LineImage` crops via adaptive horizontal ink projection.
///
/// Automatically suppresses static vertical window borders/scrollbars (`>80%` ink columns)
/// and trims horizontal whitespace margins per detected text band.
#[must_use]
pub fn segment_lines(gray: &[u8], width: usize, height: usize) -> Vec<LineImage> {
    let Some(total) = width.checked_mul(height) else {
        return Vec::new();
    };
    if width == 0 || height == 0 || gray.len() < total {
        return Vec::new();
    }
    let bg_med = median_pixel(&gray[..total]);
    let fg_mask = compute_fg_mask(&gray[..total], width, height, bg_med);

    let mut row_ink = vec![0usize; height];
    for y in 0..height {
        let row = &fg_mask[y * width..(y + 1) * width];
        row_ink[y] = row.iter().filter(|&&v| v).count();
    }

    let min_ink = (width / 250).max(2);
    let bands = find_ink_bands(&row_ink, min_ink);
    if bands.is_empty() {
        let new_w = ((width as f32 * LINE_HEIGHT as f32) / height.max(1) as f32)
            .round()
            .clamp(8.0, 4096.0) as usize;
        return vec![resize_line(gray, width, height, new_w, LINE_HEIGHT)];
    }

    bands
        .into_iter()
        .map(|(y0, y1)| crop_and_resize_band(gray, &fg_mask, width, height, y0, y1))
        .collect()
}

fn median_pixel(pixels: &[u8]) -> u8 {
    let mut hist = [0usize; 256];
    for &p in pixels {
        hist[usize::from(p)] += 1;
    }
    let half = pixels.len() / 2 + 1;
    let mut acc = 0usize;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc >= half {
            return val as u8;
        }
    }
    255
}

fn compute_fg_mask(gray: &[u8], width: usize, height: usize, bg_med: u8) -> Vec<bool> {
    let mut mask = vec![false; width * height];
    let mut col_ink = vec![0usize; width];
    for y in 0..height {
        for x in 0..width {
            let diff = gray[y * width + x].abs_diff(bg_med);
            if diff > 28 {
                mask[y * width + x] = true;
                col_ink[x] += 1;
            }
        }
    }
    // Suppress static vertical borders/scrollbars (>80% of rows marked as ink).
    let border_thr = (height * 4) / 5;
    if height >= 20 {
        for x in 0..width {
            if col_ink[x] > border_thr {
                for y in 0..height {
                    mask[y * width + x] = false;
                }
            }
        }
    }
    mask
}

fn find_ink_bands(row_ink: &[usize], min_ink: usize) -> Vec<(usize, usize)> {
    let mut bands = Vec::new();
    let mut in_band = false;
    let mut start = 0usize;
    for (y, &cnt) in row_ink.iter().enumerate() {
        if cnt >= min_ink && !in_band {
            in_band = true;
            start = y;
        } else if cnt < min_ink && in_band {
            in_band = false;
            if y - start >= 2 {
                bands.push((start, y));
            }
        }
    }
    if in_band && row_ink.len() - start >= 2 {
        bands.push((start, row_ink.len()));
    }
    bands
}

fn crop_and_resize_band(
    gray: &[u8],
    fg_mask: &[bool],
    width: usize,
    height: usize,
    y0: usize,
    y1: usize,
) -> LineImage {
    let band_h = (y1 - y0).max(1);
    let pad_y = (band_h / 4).max(2);
    let cy0 = y0.saturating_sub(pad_y);
    let cy1 = (y1 + pad_y).min(height);
    let ch = (cy1 - cy0).max(1);

    let (mut min_x, mut max_x) = (width, 0usize);
    for y in y0..y1 {
        for x in 0..width {
            if fg_mask[y * width + x] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    let pad_x = (band_h / 2).max(8);
    let (cx0, cx1) = if min_x <= max_x {
        (min_x.saturating_sub(pad_x), (max_x + 1 + pad_x).min(width))
    } else {
        (0, width)
    };
    let cw = (cx1 - cx0).max(1);

    let mut sub = vec![255u8; cw * ch];
    for r in 0..ch {
        let src_row = (cy0 + r) * width;
        sub[r * cw..(r + 1) * cw].copy_from_slice(&gray[src_row + cx0..src_row + cx1]);
    }
    let new_w = ((cw as f32 * LINE_HEIGHT as f32) / ch as f32)
        .round()
        .clamp(8.0, 4096.0) as usize;
    resize_line(&sub, cw, ch, new_w, LINE_HEIGHT)
}

/// Collection of loaded TTF/OTF monospace fonts with deterministic fallback.
pub struct FontBank {
    fonts: Vec<(String, fontdue::Font)>,
}

impl FontBank {
    /// Discover and load standard monospace fonts from the host system (Linux + macOS, deduplicated).
    #[must_use]
    pub fn discover_system_monospace() -> Self {
        let home = std::env::var("HOME").unwrap_or_default();
        let candidates = [
            format!("{home}/.local/share/fonts/jetbrains-mono/JetBrainsMono-Regular.ttf"),
            format!("{home}/Library/Fonts/JetBrainsMono-Regular.ttf"),
            format!("{home}/.local/share/fonts/SourceCodePro-Regular.otf"),
            format!("{home}/.local/share/fonts/SourceCodePro-Semibold.otf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf".to_string(),
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf".to_string(),
            "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf".to_string(),
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf".to_string(),
            "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf".to_string(),
            "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf".to_string(),
            "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf".to_string(),
            "/System/Library/Fonts/SFNSMono.ttf".to_string(),
            "/System/Library/Fonts/Menlo.ttc".to_string(),
            "/System/Library/Fonts/Supplemental/Courier New.ttf".to_string(),
            "/usr/share/fonts/truetype/msttcorefonts/Courier_New.ttf".to_string(),
            "/usr/share/fonts/truetype/msttcorefonts/Andale_Mono.ttf".to_string(),
        ];
        Self::from_paths(&candidates)
    }

    /// Discover proportional serif/sans-serif system fonts for honest Latin prose
    /// anti-forgetting evaluation (separate from monospace code fonts).
    #[must_use]
    pub fn discover_system_proportional() -> Self {
        let candidates = vec![
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf".to_string(),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf".to_string(),
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf".to_string(),
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf".to_string(),
            "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf".to_string(),
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf".to_string(),
            "/usr/share/fonts/truetype/freefont/FreeSerif.ttf".to_string(),
            "/System/Library/Fonts/Supplemental/Georgia.ttf".to_string(),
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf".to_string(),
        ];
        Self::from_paths(&candidates)
    }

    /// Load fonts from explicit paths, silently skipping missing or unreadable files.
    #[must_use]
    pub fn from_paths(paths: &[String]) -> Self {
        let mut fonts = Vec::new();
        for p in paths {
            let path = Path::new(p);
            if let Ok(bytes) = std::fs::read(path) {
                if let Ok(font) = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default())
                {
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("mono")
                        .to_string();
                    fonts.push((name, font));
                }
            }
        }
        Self { fonts }
    }

    /// Empty bank that always uses the embedded deterministic pixel rasterizer (for hermetic tests).
    #[must_use]
    pub fn bitmap_only() -> Self {
        Self { fonts: Vec::new() }
    }

    /// Number of loaded TrueType/OpenType fonts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fonts.len()
    }

    /// True if no system TTF/OTF fonts were loaded (fallback bitmap mode).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }

    /// Names of loaded fonts.
    #[must_use]
    pub fn font_names(&self) -> Vec<String> {
        self.fonts.iter().map(|(n, _)| n.clone()).collect()
    }

    /// Split the loaded font bank into `(seen_train, unseen_eval)` banks so
    /// font-generalization can be falsified on completely unseen typefaces.
    #[must_use]
    pub fn split_unseen(&self, unseen_count: usize) -> (Self, Self) {
        if self.fonts.len() <= unseen_count || unseen_count == 0 {
            return (Self { fonts: Vec::new() }, Self { fonts: Vec::new() });
        }
        let split_at = self.fonts.len() - unseen_count;
        let seen = self.fonts[..split_at]
            .iter()
            .map(|(n, f)| (n.clone(), f.clone()))
            .collect();
        let unseen = self.fonts[split_at..]
            .iter()
            .map(|(n, f)| (n.clone(), f.clone()))
            .collect();
        (Self { fonts: seen }, Self { fonts: unseen })
    }

    /// Render a single line of text with deterministic styling and optional slide/video degradation.
    #[must_use]
    pub fn render_line(&self, text: &str, opts: &RenderOptions, seed: u64) -> LineImage {
        let mut rng = StdRng::seed_from_u64(seed);
        if self.fonts.is_empty() {
            return render_bitmap_fallback(text, opts, &mut rng);
        }
        let font_idx = opts
            .font_index
            .unwrap_or_else(|| rng.gen_range(0..self.fonts.len()))
            % self.fonts.len();
        let (_, font) = &self.fonts[font_idx];
        let px_size = opts
            .font_size
            .unwrap_or_else(|| rng.gen_range(28.0_f32..42.0_f32));

        // Measure glyphs and lay them out horizontally (with optional code-digraph tight kerning
        // to simulate JetBrains Mono / Fira Code ligatures like `->`, `=>`, `::`, `!=`, `<=`, `>=`).
        let chars: Vec<char> = text.chars().collect();
        let tight_digraphs = opts.apply_degradation && rng.gen_bool(0.5);
        let mut glyphs = Vec::with_capacity(chars.len());
        let mut cursor_x = 12.0_f32;
        for (idx, &ch) in chars.iter().enumerate() {
            let (metrics, bitmap) = font.rasterize(ch, px_size);
            glyphs.push((cursor_x, metrics, bitmap));
            let mut adv = metrics.advance_width.max(px_size * 0.45);
            if tight_digraphs && is_code_digraph_start(ch, chars.get(idx + 1).copied()) {
                adv *= rng.gen_range(0.65_f32..0.85_f32);
            }
            cursor_x += adv;
        }
        let width = ((cursor_x + 14.0).ceil() as usize).clamp(32, 1600);
        let (bg, fg) = theme_colors(opts.dark_theme, &mut rng);
        let mut pixels = vec![bg; LINE_HEIGHT * width];

        let baseline = opts
            .baseline_y
            .unwrap_or_else(|| rng.gen_range(43.0_f32..49.0_f32));
        for (gx, metrics, bitmap) in &glyphs {
            blend_glyph(&mut pixels, width, *gx, baseline, metrics, bitmap, fg);
        }

        let mut img = LineImage {
            pixels,
            width,
            height: LINE_HEIGHT,
        };
        if opts.apply_degradation {
            apply_video_slide_degradation(&mut img, &mut rng);
        }
        img
    }
}

/// Options controlling synthetic line rendering.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// Specific font index into `FontBank` (`None` = random from seed).
    pub font_index: Option<usize>,
    /// Font size in pixels (`None` = random in `28..42`).
    pub font_size: Option<f32>,
    /// Baseline Y coordinate (`None` = random in `43..49`).
    pub baseline_y: Option<f32>,
    /// Render with a dark terminal/IDE background (`true`) or light background (`false`).
    pub dark_theme: bool,
    /// Apply slide/video compression artifacts (blur, downscale, noise).
    pub apply_degradation: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            font_index: None,
            font_size: None,
            baseline_y: None,
            dark_theme: false,
            apply_degradation: true,
        }
    }
}

fn is_code_digraph_start(a: char, b: Option<char>) -> bool {
    matches!(
        (a, b),
        ('-' | '=', Some('>'))
            | (':', Some(':'))
            | ('!' | '<' | '>' | '+', Some('='))
            | ('(', Some(')'))
    )
}

fn blend_glyph(
    pixels: &mut [u8],
    width: usize,
    gx: f32,
    baseline: f32,
    metrics: &fontdue::Metrics,
    bitmap: &[u8],
    fg: u8,
) {
    let x0 = (gx + metrics.xmin as f32).round() as isize;
    let y0 = (baseline - metrics.height as f32 - metrics.ymin as f32).round() as isize;
    for row in 0..metrics.height {
        let py = y0 + row as isize;
        if py < 0 || py >= LINE_HEIGHT as isize {
            continue;
        }
        for col in 0..metrics.width {
            let px = x0 + col as isize;
            if px < 0 || px >= width as isize {
                continue;
            }
            let cov = f32::from(bitmap[row * metrics.width + col]) / 255.0;
            if cov > 0.0 {
                let idx = (py as usize) * width + (px as usize);
                let cur = f32::from(pixels[idx]);
                pixels[idx] = (cur * (1.0 - cov) + f32::from(fg) * cov).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn theme_colors(dark_theme: bool, rng: &mut StdRng) -> (u8, u8) {
    if dark_theme {
        let bg = rng.gen_range(10u8..36u8);
        let fg = rng.gen_range(185u8..250u8);
        (bg, fg)
    } else {
        let bg = rng.gen_range(235u8..255u8);
        let fg = rng.gen_range(0u8..45u8);
        (bg, fg)
    }
}

fn apply_video_slide_degradation(img: &mut LineImage, rng: &mut StdRng) {
    // 1. Optional gentle 3x3 blur (simulates 720p/1080p video downscaling).
    if rng.gen_bool(0.45) && img.width >= 3 && img.height >= 3 {
        let w = img.width;
        let h = img.height;
        let src = img.pixels.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let sum = u32::from(src[(y - 1) * w + x])
                    + u32::from(src[(y + 1) * w + x])
                    + u32::from(src[y * w + (x - 1)])
                    + u32::from(src[y * w + (x + 1)])
                    + 4 * u32::from(src[y * w + x]);
                img.pixels[y * w + x] = (sum / 8) as u8;
            }
        }
    }
    // 2. Mild additive Gaussian-like noise + quantization (simulates JPEG/H.264 blocks).
    if rng.gen_bool(0.5) {
        let amp = rng.gen_range(2i16..7i16);
        for p in &mut img.pixels {
            let n = rng.gen_range(-amp..=amp);
            *p = (i16::from(*p) + n).clamp(0, 255) as u8;
        }
    }
}

fn render_bitmap_fallback(text: &str, opts: &RenderOptions, rng: &mut StdRng) -> LineImage {
    let char_w = 12usize;
    let width = (text.chars().count() * char_w + 24).clamp(32, 1600);
    let (bg, fg) = theme_colors(opts.dark_theme, rng);
    let mut pixels = vec![bg; LINE_HEIGHT * width];
    for (idx, ch) in text.chars().enumerate() {
        let code = ch as u32;
        if ch == ' ' {
            continue;
        }
        let x0 = 12 + idx * char_w;
        // Deterministic distinct vertical/horizontal stroke signature per ASCII code.
        for row in 0..24usize {
            for col in 0..8usize {
                let hash = code
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add((row as u32) * 31 + (col as u32) * 17);
                if (hash >> 24).trailing_zeros() >= 2 {
                    let py = 20 + row;
                    let px = x0 + col;
                    if px < width && py < LINE_HEIGHT {
                        pixels[py * width + px] = fg;
                    }
                }
            }
        }
    }
    LineImage {
        pixels,
        width,
        height: LINE_HEIGHT,
    }
}

fn resize_line(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> LineImage {
    if sh > dh || sw > dw {
        return resize_area(src, sw, sh, dw, dh);
    }
    resize_bilinear(src, sw, sh, dw, dh)
}

fn resize_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> LineImage {
    let mut out = vec![255u8; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return LineImage {
            pixels: out,
            width: dw,
            height: dh,
        };
    }
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let y0 = ((y as f32) * sy_scale).floor() as usize;
        let y1 = (((y + 1) as f32) * sy_scale).ceil().min(sh as f32) as usize;
        for x in 0..dw {
            let x0 = ((x as f32) * sx_scale).floor() as usize;
            let x1 = (((x + 1) as f32) * sx_scale).ceil().min(sw as f32) as usize;
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for sy in y0..y1.max(y0 + 1).min(sh) {
                for sx in x0..x1.max(x0 + 1).min(sw) {
                    sum += u64::from(src[sy * sw + sx]);
                    cnt += 1;
                }
            }
            out[y * dw + x] = (sum / cnt.max(1)) as u8;
        }
    }
    LineImage {
        pixels: out,
        width: dw,
        height: dh,
    }
}

fn resize_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> LineImage {
    let mut out = vec![255u8; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return LineImage {
            pixels: out,
            width: dw,
            height: dh,
        };
    }
    let sx_scale = sw as f32 / dw.max(1) as f32;
    let sy_scale = sh as f32 / dh.max(1) as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);
            let p00 = f32::from(src[y0 * sw + x0]);
            let p01 = f32::from(src[y0 * sw + x1]);
            let p10 = f32::from(src[y1 * sw + x0]);
            let p11 = f32::from(src[y1 * sw + x1]);
            let top = p00 * (1.0 - wx) + p01 * wx;
            let bot = p10 * (1.0 - wx) + p11 * wx;
            out[y * dw + x] = (top * (1.0 - wy) + bot * wy).clamp(0.0, 255.0) as u8;
        }
    }
    LineImage {
        pixels: out,
        width: dw,
        height: dh,
    }
}

/// Curated hard code/terminal/TUI lines targeting known OCR failure modes
/// (`0/O`, `1/l/I`, `->`, `=>`, `::`, `<()>`, `&mut`, `'a`, CLI flags, `cargo`/`apr` output).
#[must_use]
pub fn builtin_code_terminal_lines() -> Vec<String> {
    vec![
        "fn main() -> Result<()> {".to_string(),
        "pub fn run(cfg: &mut Config) -> Result<Vec<f32>> {".to_string(),
        "let mut ctx = RecipeContext::new(\"pleias_ocr_code\")?;".to_string(),
        "impl<'a> Iterator for TokenIter<'a> {".to_string(),
        "match status { Ok(0) => true, Err(e) => return Err(e) }".to_string(),
        "assert_eq!(x0, 0x00FF_1010_u32); // O vs 0, l vs 1 vs I".to_string(),
        "cargo test --all-features -- --nocapture".to_string(),
        "cargo clippy --all-targets -- -D warnings".to_string(),
        "apr finetune base.apr --method lora --rank 16 -o out/".to_string(),
        "apr publish ./release paiml/pleias-ocr-code-apr --license mit".to_string(),
        "error[E0308]: mismatched types -> expected `usize`, found `i32`".to_string(),
        "test result: ok. 42 passed; 0 failed; 0 ignored; 0.18s".to_string(),
        "for (i, &val) in slice.iter().enumerate() { sum += val; }".to_string(),
        "def decode_ctc(logits: np.ndarray, blank: int = 0) -> str:".to_string(),
        "curl -sSL https://huggingface.co/paiml/pleias-ocr-code-apr".to_string(),
        "git checkout -b feat/pleias-ocr-code-apr main".to_string(),
        "#[derive(Debug, Clone, PartialEq, Eq, Serialize)]".to_string(),
        "if idx != prev && idx > 1 { out.push_str(&chars[idx - 2]); }".to_string(),
        "let inv_std = 1.0_f32 / (var + 1e-5_f32).sqrt();".to_string(),
        "pmat analyze tdg --path . --min-grade A".to_string(),
        "cbtop | GPU: RTX 4090 | 98.4% | 142.7 tok/s | 0.41 ms".to_string(),
        "export RUSTFLAGS=\"-C target-cpu=native\" && cargo build --release".to_string(),
        "Vec::<Option<(usize, f32)>>::with_capacity(1024)".to_string(),
        "Result<HashMap<String, Vec<u8>>, CookbookError>".to_string(),
    ]
}

/// Curated general Latin prose lines (40 diverse sentences) used as an anti-forgetting control set.
#[must_use]
pub fn builtin_general_latin_lines() -> Vec<String> {
    vec![
        "The quick brown fox jumps over the lazy dog.".to_string(),
        "Sovereign AI requires reproducible, verifiable software artifacts.".to_string(),
        "Optical character recognition converts scanned pages into text.".to_string(),
        "Every model checkpoint is validated against deterministic benchmarks.".to_string(),
        "Modern compilers optimize tight loops for vector execution units.".to_string(),
        "In 2026, lightweight neural networks run efficiently on edge devices.".to_string(),
        "Quality gates prevent regressions before code reaches production.".to_string(),
        "Scientific papers combine equations, tables, and structured prose.".to_string(),
        "Clear documentation helps engineers reproduce experimental results.".to_string(),
        "Zero-dependency binaries simplify deployment across Linux and macOS.".to_string(),
        "Modular pipelines separate detection, routing, and line recognition.".to_string(),
        "Pragmatic engineering favors measurable evidence over speculation.".to_string(),
        "Quarterly revenue increased by fourteen percent compared to last year.".to_string(),
        "The committee reviewed forty-two proposals before selecting three finalists.".to_string(),
        "Please submit all signed invoices before Friday, December 18, 2026.".to_string(),
        "Distributed consensus algorithms tolerate network partitions and delays.".to_string(),
        "High-resolution scans preserve fine typographic details in historical books.".to_string(),
        "Memory safety eliminates entire classes of security vulnerabilities.".to_string(),
        "Automated testing catches subtle regressions during continuous integration.".to_string(),
        "Public datasets accelerate open research in document understanding.".to_string(),
        "Deterministic builds ensure identical binary outputs from identical inputs.".to_string(),
        "Quantization reduces model storage by four times with minimal accuracy loss.".to_string(),
        "Clean interfaces separate low-level tensor kernels from application logic.".to_string(),
        "Early winter storms brought heavy snow across the northern mountain passes.".to_string(),
        "The museum cataloged over three thousand manuscripts from the sixteenth century."
            .to_string(),
        "Renewable energy storage remains a central challenge for modern grids.".to_string(),
        "Careful calibration improves confidence estimates in sequence classifiers.".to_string(),
        "Independent audits verify compliance with open-source licensing terms.".to_string(),
        "Lightweight browser runtimes execute compiled WebAssembly near native speed.".to_string(),
        "Acoustic models map spectral frames directly onto phonetic sequences.".to_string(),
        "Balanced curricula prevent neural networks from forgetting earlier domains.".to_string(),
        "Simple, orthogonal abstractions outlast complex frameworks in production.".to_string(),
        "Researchers published the complete evaluation methodology alongside the weights."
            .to_string(),
        "Table structure recovery depends on accurate reading order and span alignment."
            .to_string(),
        "Local inference protects sensitive financial and medical records from exposure."
            .to_string(),
        "Latency budgets constrain both model depth and memory bandwidth usage.".to_string(),
        "Consistent formatting makes code reviews faster and less error-prone.".to_string(),
        "Regularization anchors fine-tuned parameters near their pretrained initialization."
            .to_string(),
        "Synthetic data generation unlocks unlimited labeled examples for rare scripts."
            .to_string(),
        "Reproducible receipts turn benchmark claims into falsifiable engineering facts."
            .to_string(),
    ]
}

fn is_interesting_code_line(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 12 || trimmed.len() > 72 {
        return None;
    }
    if trimmed.starts_with("//") || trimmed.starts_with("///") {
        return None;
    }
    if !trimmed.bytes().all(|b| (32..=126).contains(&b)) {
        return None;
    }
    let has_punct = trimmed.chars().any(|c| {
        matches!(
            c,
            '(' | ')' | '{' | '}' | ':' | '-' | '=' | '<' | '>' | '&' | '[' | ']'
        )
    });
    has_punct.then(|| trimmed.to_string())
}

/// Deterministic train/eval partition for mined source lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorpusSplit {
    /// All lines (no hash partition).
    All,
    /// Strictly training lines (~80%, `blake3(line)[0] >= 51`).
    Train,
    /// Strictly held-out evaluation lines (~20%, `blake3(line)[0] < 51`).
    Eval,
}

/// Mine deduplicated printable-ASCII source lines from a directory tree (excluding curated lines).
#[must_use]
pub fn mine_code_lines(root: impl AsRef<Path>, max_lines: usize, seed: u64) -> Vec<String> {
    mine_code_lines_split(root, max_lines, seed, CorpusSplit::All)
}

/// Mine deduplicated source lines restricted to a deterministic content-hash partition
/// so training and evaluation splits are mathematically disjoint regardless of seed.
#[must_use]
pub fn mine_code_lines_split(
    root: impl AsRef<Path>,
    max_lines: usize,
    seed: u64,
    split: CorpusSplit,
) -> Vec<String> {
    let mut files = Vec::new();
    collect_source_files(root.as_ref(), &mut files);
    files.sort();

    let mut seen: std::collections::HashSet<String> =
        builtin_code_terminal_lines().into_iter().collect();
    let mut lines = Vec::new();
    for path in files {
        if let Ok(content) = std::fs::read_to_string(&path) {
            for line in content.lines().filter_map(is_interesting_code_line) {
                let in_split = match split {
                    CorpusSplit::All => true,
                    CorpusSplit::Eval => blake3::hash(line.as_bytes()).as_bytes()[0] < 51,
                    CorpusSplit::Train => blake3::hash(line.as_bytes()).as_bytes()[0] >= 51,
                };
                if in_split && seen.insert(line.clone()) {
                    lines.push(line);
                }
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(seed);
    for i in (1..lines.len()).rev() {
        let j = rng.gen_range(0..=i);
        lines.swap(i, j);
    }
    lines.truncate(max_lines);
    lines
}

fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, "target" | ".git" | ".pmat" | "node_modules") {
                continue;
            }
            collect_source_files(&path, out);
        } else if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            if matches!(ext, "rs" | "py" | "sh" | "toml") {
                out.push(path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_crop_detection_and_inversion_work() {
        let bank = FontBank::bitmap_only();
        let dark = bank.render_line(
            "fn main() -> Result<()>",
            &RenderOptions {
                dark_theme: true,
                apply_degradation: false,
                ..Default::default()
            },
            1,
        );
        let light = bank.render_line(
            "fn main() -> Result<()>",
            &RenderOptions {
                dark_theme: false,
                apply_degradation: false,
                ..Default::default()
            },
            2,
        );
        assert!(dark.is_dark_crop(), "dark theme should be detected");
        assert!(!light.is_dark_crop(), "light theme should not be dark");

        let (t_dark, w, w_pad) = dark.to_model_input(true);
        assert_eq!(w_pad % 4, 0);
        assert!(w_pad >= w);
        assert_eq!(t_dark.len(), LINE_HEIGHT * w_pad);
        // After inversion, background pixels should be near 0.0 (not 1.0).
        let mean: f32 = t_dark.iter().sum::<f32>() / t_dark.len() as f32;
        assert!(
            mean < 0.3,
            "inverted dark crop background should be ~0, got {mean}"
        );
    }

    #[test]
    fn segment_lines_splits_multiline_dark_and_light_images() {
        let w = 120usize;
        let h = 90usize;
        // Two horizontal text bands on white background (y=12..26 and y=52..68)
        let mut light = vec![250u8; w * h];
        for y in 12..26 {
            for x in 10..110 {
                light[y * w + x] = 20;
            }
        }
        for y in 52..68 {
            for x in 10..110 {
                light[y * w + x] = 20;
            }
        }
        let bands_l = segment_lines(&light, w, h);
        assert_eq!(bands_l.len(), 2);
        assert!(bands_l.iter().all(|b| b.height == LINE_HEIGHT));

        // Inverted dark-mode screenshot
        let dark: Vec<u8> = light.iter().map(|&p| 255 - p).collect();
        let bands_d = segment_lines(&dark, w, h);
        assert_eq!(bands_d.len(), 2);
    }

    #[test]
    fn render_is_deterministic_for_same_seed() {
        let bank = FontBank::bitmap_only();
        let opts = RenderOptions::default();
        let a = bank.render_line("cargo test --all-features", &opts, 99);
        let b = bank.render_line("cargo test --all-features", &opts, 99);
        assert_eq!(a.width, b.width);
        assert_eq!(a.pixels, b.pixels);
    }
}
