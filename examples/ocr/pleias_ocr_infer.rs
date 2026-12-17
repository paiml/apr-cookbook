//! # Recipe: Pure-Rust Code & Terminal Line OCR Inference (`.apr`)
//!
//! Contract: contracts/recipe-iiur-v1.yaml, contracts/pleias-ocr-code-v1.yaml
//! **Category**: OCR / Inference
//! **Isolation Level**: Full (offline deterministic default; real `.apr` / PNG via CLI)
//! **Idempotency**: Guaranteed
//!
//! Runs zero-Python, pure-Rust CTC line recognition using a `RecBase` `.apr` or
//! `SafeTensors` model on code/terminal PNG crops (with automatic dark-mode inversion,
//! sibling `vocab.json` auto-discovery, and `--multiline` screenshot segmentation).
//!
//! ## Run Command
//! ```bash
//! # Offline deterministic smoke test (random weights)
//! cargo run --example pleias_ocr_infer
//!
//! # Real model: download once, then infer (auto-discovers sibling vocab.json)
//! curl -fsSLO https://huggingface.co/paiml/pleias-ocr-code-apr/resolve/main/pleias-ocr-code-int8.apr
//! curl -fsSLO https://huggingface.co/paiml/pleias-ocr-code-apr/resolve/main/vocab.json
//! cargo run --release --example pleias_ocr_infer -- \
//!   --model pleias-ocr-code-int8.apr --text "fn main() -> Result<()> {}" --dark
//! cargo run --release --example pleias_ocr_infer -- \
//!   --model pleias-ocr-code-int8.apr --image terminal_screenshot.png --multiline
//! ```

use apr_cookbook::ocr::ctc::ctc_greedy_decode;
use apr_cookbook::ocr::model::{RecBase, RecBaseConfig};
use apr_cookbook::ocr::synth::{FontBank, LineImage, RenderOptions};
use apr_cookbook::ocr::Vocab;
use apr_cookbook::prelude::*;
use clap::Parser;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "pleias_ocr_infer")]
struct Args {
    /// Path to `.apr` or `.safetensors` model file (omit for offline random-weight smoke test).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Path to `vocab.json` or `vocabs.json` (auto-discovered next to `--model` if omitted).
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Optional PNG line or screenshot image to recognize.
    #[arg(long)]
    image: Option<PathBuf>,

    /// Synthetic text to render when `--image` is not supplied.
    #[arg(long, default_value = "fn main() -> Result<()> {}")]
    text: String,

    /// Render synthetic line with dark terminal background.
    #[arg(long, default_value_t = false)]
    dark: bool,

    /// Segment a multi-line terminal/IDE screenshot PNG into individual lines before OCR.
    #[arg(long, default_value_t = false)]
    multiline: bool,

    /// Print only recognized text lines (no timing/confidence header).
    #[arg(long, default_value_t = false, conflicts_with = "json")]
    raw: bool,

    /// Output structured JSON.
    #[arg(long, default_value_t = false)]
    json: bool,
}

fn load_model_auto(path: &Path) -> Result<RecBase> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_lowercase();
    if ext == "safetensors" {
        RecBase::load_safetensors(path)
    } else {
        RecBase::load_apr(path)
    }
}

fn resolve_vocab(args: &Args) -> Result<Vocab> {
    if let Some(ref p) = args.vocab {
        return Vocab::from_json_file(p);
    }
    if let Some(ref mp) = args.model {
        if let Some(sibling) = Vocab::discover_sibling(mp) {
            return Vocab::from_json_file(sibling);
        }
    }
    Ok(Vocab::default_ascii())
}

fn run_multiline(args: &Args, model: &RecBase, vocab: &Vocab, img_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let lines = LineImage::load_png_multiline(img_path)?;
    let mut rows = Vec::with_capacity(lines.len());
    for line in &lines {
        let (input, w, w_pad) = line.to_model_input(true);
        let out = model.forward(&input, w, w_pad);
        let (pred, conf) = ctc_greedy_decode(&out.logits, out.t_len, out.ncls, vocab);
        rows.push((pred, conf, line.width, out.t_len, line.is_dark_crop()));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if args.json {
        let joined = rows
            .iter()
            .map(|(t, ..)| t.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let json_rows: Vec<serde_json::Value> = rows
            .iter()
            .enumerate()
            .map(|(i, (t, c, w, f, d))| {
                serde_json::json!({
                    "line": i + 1,
                    "text": t,
                    "confidence": c,
                    "width_px": w,
                    "frames": f,
                    "dark_crop": d,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "image": img_path.display().to_string(),
                "text": joined,
                "elapsed_ms": elapsed_ms,
                "lines": json_rows,
            }))
            .map_err(|e| CookbookError::Serialization(e.to_string()))?
        );
    } else if args.raw {
        for (pred, ..) in &rows {
            println!("{pred}");
        }
    } else {
        println!(
            "Segmented {} line(s) from {} in {:.2}ms",
            rows.len(),
            img_path.display(),
            elapsed_ms
        );
        for (idx, (pred, conf, ..)) in rows.iter().enumerate() {
            println!("[{:02}] (conf={conf:.4}) {pred}", idx + 1);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _ctx = RecipeContext::new("pleias_ocr_infer")?;

    if args.multiline && args.image.is_none() {
        return Err(CookbookError::Validation(
            "--multiline requires --image <screenshot.png>".to_string(),
        ));
    }
    if args.dark && args.image.is_some() {
        eprintln!("warning: --dark only applies to synthetic --text rendering (dark PNGs are auto-detected)");
    }

    let vocab = resolve_vocab(&args)?;
    let model = if let Some(ref p) = args.model {
        let m = load_model_auto(p)?;
        vocab.validate_for_model(m.config.ncls)?;
        m
    } else {
        eprintln!(
            "[demo mode] No --model provided; running offline smoke test with random untrained weights."
        );
        eprintln!(
            "[demo mode] Download real weights: https://huggingface.co/paiml/pleias-ocr-code-apr"
        );
        RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42)
    };

    if args.multiline {
        if let Some(ref p) = args.image {
            return run_multiline(&args, &model, &vocab, p);
        }
    }

    let img = if let Some(ref p) = args.image {
        let (line_img, orig_h) = LineImage::load_png_with_orig_height(p)?;
        if orig_h > 128 {
            eprintln!(
                "warning: image `{}` has height {orig_h}px (>128px); pass --multiline for multi-line screenshots",
                p.display()
            );
        }
        line_img
    } else {
        let bank = if args.model.is_some() {
            let b = FontBank::discover_system_monospace();
            if b.is_empty() {
                eprintln!(
                    "warning: no system monospace TTF/OTF fonts found; synthetic --text rendering uses bitmap fallback"
                );
            }
            b
        } else {
            FontBank::bitmap_only()
        };
        bank.render_line(
            &args.text,
            &RenderOptions {
                dark_theme: args.dark,
                apply_degradation: false,
                ..Default::default()
            },
            42,
        )
    };

    let t0 = Instant::now();
    let (input, w, w_pad) = img.to_model_input(true);
    let out = model.forward(&input, w, w_pad);
    let (pred, conf) = ctc_greedy_decode(&out.logits, out.t_len, out.ncls, &vocab);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "text": pred,
                "confidence": conf,
                "width_px": img.width,
                "frames": out.t_len,
                "dark_crop": img.is_dark_crop(),
                "elapsed_ms": elapsed_ms,
            }))
            .map_err(|e| CookbookError::Serialization(e.to_string()))?
        );
    } else if args.raw {
        println!("{pred}");
    } else {
        println!(
            "width={}px frames={} dark={} elapsed={:.2}ms conf={:.4}",
            img.width,
            out.t_len,
            img.is_dark_crop(),
            elapsed_ms,
            conf
        );
        println!("prediction: {pred}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_inference_is_deterministic() {
        let vocab = Vocab::default_ascii();
        let model = RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42);
        let bank = FontBank::bitmap_only();
        let img = bank.render_line("cargo test", &RenderOptions::default(), 7);
        let (inp, w, w_pad) = img.to_model_input(true);
        let a = model.forward(&inp, w, w_pad);
        let b = model.forward(&inp, w, w_pad);
        assert_eq!(a.logits, b.logits);
    }

    #[test]
    fn vocab_mismatch_is_rejected() {
        let vocab = Vocab::default_ascii();
        assert!(vocab.validate_for_model(2595).is_err());
        assert!(vocab.validate_for_model(97).is_ok());
    }
}
