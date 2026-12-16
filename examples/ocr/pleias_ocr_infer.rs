//! # Recipe: Pure-Rust Code & Terminal Line OCR Inference (`.apr`)
//!
//! Contract: contracts/recipe-iiur-v1.yaml, contracts/pleias-ocr-code-v1.yaml
//! **Category**: OCR / Inference
//! **Isolation Level**: Full (offline deterministic default; real `.apr` / PNG via CLI)
//! **Idempotency**: Guaranteed
//!
//! Runs zero-Python, pure-Rust CTC line recognition using a `RecBase` `.apr` or
//! `SafeTensors` model on code/terminal PNG crops (with automatic dark-mode inversion).
//!
//! ## Run Command
//! ```bash
//! cargo run --example pleias_ocr_infer
//! cargo run --release --example pleias_ocr_infer -- \
//!   --model /path/to/pleias-ocr-code-fp32.apr \
//!   --vocab /path/to/vocab.json \
//!   --image /path/to/line.png
//! ```

use apr_cookbook::ocr::ctc::ctc_greedy_decode;
use apr_cookbook::ocr::model::{RecBase, RecBaseConfig};
use apr_cookbook::ocr::synth::{FontBank, LineImage, RenderOptions};
use apr_cookbook::ocr::Vocab;
use apr_cookbook::prelude::*;
use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "pleias_ocr_infer")]
struct Args {
    /// Path to `.apr` or `.safetensors` model file (omit for offline synthetic demo).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Path to `vocab.json` or upstream `vocabs.json`.
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Optional PNG line image to recognize.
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
}

fn load_model_auto(path: &PathBuf) -> Result<RecBase> {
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

fn main() -> Result<()> {
    let args = Args::parse();
    let _ctx = RecipeContext::new("pleias_ocr_infer")?;

    let vocab = match args.vocab {
        Some(ref p) => Vocab::from_json_file(p)?,
        None => Vocab::default_ascii(),
    };
    let model = match args.model {
        Some(ref p) => load_model_auto(p)?,
        None => RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42),
    };

    if args.multiline {
        if let Some(ref p) = args.image {
            let lines = LineImage::load_png_multiline(p)?;
            println!("Segmented {} line(s) from {}", lines.len(), p.display());
            for (idx, line) in lines.iter().enumerate() {
                let (input, w, w_pad) = line.to_model_input(true);
                let out = model.forward(&input, w, w_pad);
                let (pred, conf) = ctc_greedy_decode(&out.logits, out.t_len, out.ncls, &vocab);
                println!("[{:02}] (conf={conf:.4}) {pred}", idx + 1);
            }
            return Ok(());
        }
    }

    let img = if let Some(ref p) = args.image {
        LineImage::load_png(p)?
    } else {
        let bank = if args.model.is_some() {
            FontBank::discover_system_monospace()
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

    println!(
        "width={}px frames={} dark={} elapsed={:.2}ms conf={:.4}",
        img.width,
        out.t_len,
        img.is_dark_crop(),
        elapsed_ms,
        conf
    );
    println!("prediction: {pred}");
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
}
