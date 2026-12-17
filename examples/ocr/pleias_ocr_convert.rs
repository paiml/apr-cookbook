//! # Recipe: Pleias-OCR `rec_base` SafeTensors ↔ `.apr` v2 Conversion & Parity
//!
//! Contract: contracts/recipe-iiur-v1.yaml, contracts/pleias-ocr-code-v1.yaml
//! **Category**: OCR / Format Conversion
//! **Isolation Level**: Full (offline deterministic default; optional real weights via CLI)
//! **Idempotency**: Guaranteed
//!
//! Converts `PleIAs/Pleias-OCR` `rec_base` (2.79M-parameter `RecFast` Latin line recognizer)
//! from HuggingFace `SafeTensors` into native `.apr` v2 (`FP32` and `INT8/Q8`) with
//! C-APR-PROVENANCE metadata, verifies round-trip logit parity, and optionally verifies
//! numerical parity against a reference PyTorch forward fixture.
//!
//! ## Run Command
//! ```bash
//! # Offline deterministic verification (IIUR)
//! cargo run --example pleias_ocr_convert
//!
//! # Convert real PleIAs/Pleias-OCR rec_base.safetensors to .apr (FP32 + INT8)
//! cargo run --release --example pleias_ocr_convert -- \
//!   --input /path/to/rec_base.safetensors \
//!   --out-fp32 /path/to/rec_base_fp32.apr \
//!   --out-int8 /path/to/rec_base_int8.apr
//! ```

use apr_cookbook::ocr::ctc::ctc_greedy_decode;
use apr_cookbook::ocr::model::{AprExportQuant, RecBase, RecBaseConfig};
use apr_cookbook::ocr::synth::{FontBank, RenderOptions};
use apr_cookbook::ocr::Vocab;
use apr_cookbook::prelude::*;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "pleias_ocr_convert")]
struct Args {
    /// Path to upstream `rec_base.safetensors` (omit for offline deterministic test model).
    #[arg(long)]
    input: Option<PathBuf>,

    /// Output path for FP32 `.apr` v2 file.
    #[arg(long)]
    out_fp32: Option<PathBuf>,

    /// Output path for INT8/Q8 `.apr` v2 file.
    #[arg(long)]
    out_int8: Option<PathBuf>,

    /// Optional output path for PyTorch-compatible `SafeTensors` export (`.apr` -> `.safetensors`).
    #[arg(long)]
    out_safetensors: Option<PathBuf>,

    /// Optional vocab JSON for decoding parity check.
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Optional raw f32 input tensor from PyTorch parity oracle.
    #[arg(long)]
    parity_input: Option<PathBuf>,

    /// Optional raw f32 logits tensor from PyTorch parity oracle.
    #[arg(long)]
    parity_logits: Option<PathBuf>,

    /// Width of parity input image in pixels.
    #[arg(long, default_value_t = 640)]
    parity_width: usize,
}

fn read_f32_bin(path: &std::path::Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(CookbookError::invalid_format(
            "f32 binary length not multiple of 4".to_string(),
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn verify_pytorch_parity(args: &Args, reloaded: &RecBase) -> Result<()> {
    if args.parity_input.is_some() ^ args.parity_logits.is_some() {
        return Err(CookbookError::Validation(
            "--parity-input and --parity-logits must be provided together".to_string(),
        ));
    }
    let (Some(ref pin), Some(ref plog)) = (&args.parity_input, &args.parity_logits) else {
        return Ok(());
    };
    let p_in = read_f32_bin(pin)?;
    let p_ref = read_f32_bin(plog)?;
    let w = args.parity_width;
    if w < 4 {
        return Err(CookbookError::Validation(format!(
            "--parity-width must be >= 4, got {w}"
        )));
    }
    let w_pad = w.div_ceil(4) * 4;
    if p_in.len() != 64 * w_pad {
        return Err(CookbookError::Validation(format!(
            "parity input length {} != expected 64 * {w_pad} = {}",
            p_in.len(),
            64 * w_pad
        )));
    }
    let out = reloaded.forward(&p_in, w, w_pad);
    if out.logits.len() != p_ref.len() {
        return Err(CookbookError::Validation(format!(
            "parity logits length mismatch: got {}, expected {}",
            out.logits.len(),
            p_ref.len()
        )));
    }
    let max_err = out
        .logits
        .iter()
        .zip(p_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("PyTorch numerical parity max_abs_err: {max_err:.2e}");
    if let Some(ref vp) = args.vocab {
        let vocab = Vocab::from_json_file(vp)?;
        vocab.validate_for_model(reloaded.config.ncls)?;
        let (pred, conf) = ctc_greedy_decode(&out.logits, out.t_len, out.ncls, &vocab);
        println!("Decoded parity line: {pred:?} (conf={conf:.4})");
    }
    if max_err >= 1e-4 {
        return Err(CookbookError::Validation(format!(
            "PyTorch forward parity violated: max_abs_err={max_err}"
        )));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let ctx = RecipeContext::new("pleias_ocr_convert")?;

    let (model, source_label) = if let Some(ref in_path) = args.input {
        let is_apr = in_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("apr"));
        println!("Loading weights: {}", in_path.display());
        let m = if is_apr {
            RecBase::load_apr(in_path)?
        } else {
            RecBase::load_safetensors(in_path)?
        };
        (m, in_path.display().to_string())
    } else {
        println!("Running offline deterministic IIUR conversion on tiny RecBase");
        let vocab = Vocab::default_ascii();
        (
            RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42),
            "synthetic://pleias-ocr-tiny-test".to_string(),
        )
    };

    let fp32_path = args
        .out_fp32
        .clone()
        .unwrap_or_else(|| ctx.path("rec_base_fp32.apr"));
    let int8_path = args
        .out_int8
        .clone()
        .unwrap_or_else(|| ctx.path("rec_base_int8.apr"));

    model.save_apr(
        &fp32_path,
        AprExportQuant::Fp32,
        "pleias-ocr-rec-base-fp32",
        "Pleias-OCR rec_base (RecFast ir1) converted to native APR v2 FP32",
        &source_label,
    )?;
    model.save_apr(
        &int8_path,
        AprExportQuant::Int8,
        "pleias-ocr-rec-base-int8",
        "Pleias-OCR rec_base (RecFast ir1) converted to native APR v2 INT8/Q8",
        &source_label,
    )?;
    if let Some(ref st_out) = args.out_safetensors {
        model.save_safetensors(st_out)?;
        println!("Exported SafeTensors: {}", st_out.display());
    }

    let fp32_bytes = std::fs::metadata(&fp32_path)?.len();
    let int8_bytes = std::fs::metadata(&int8_path)?.len();
    println!(
        "Exported {} params -> FP32 {} bytes ({:.2} MiB), INT8 {} bytes ({:.2} MiB, {:.2}x smaller)",
        model.param_count(),
        fp32_bytes,
        fp32_bytes as f64 / 1_048_576.0,
        int8_bytes,
        int8_bytes as f64 / 1_048_576.0,
        fp32_bytes as f64 / int8_bytes.max(1) as f64,
    );

    // Verify APR FP32 roundtrip parity.
    let reloaded = RecBase::load_apr(&fp32_path)?;
    let bank = FontBank::bitmap_only();
    let probe = bank.render_line("fn main() -> Result<()>", &RenderOptions::default(), 7);
    let (inp, w, w_pad) = probe.to_model_input(true);
    let out_orig = model.forward(&inp, w, w_pad);
    let out_reloaded = reloaded.forward(&inp, w, w_pad);
    let max_rt_err = out_orig
        .logits
        .iter()
        .zip(out_reloaded.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("APR v2 FP32 roundtrip max_abs_err: {max_rt_err:.2e}");
    if max_rt_err >= 1e-6 {
        return Err(CookbookError::Validation(format!(
            "APR v2 roundtrip parity failed: {max_rt_err}"
        )));
    }

    verify_pytorch_parity(&args, &reloaded)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_conversion_roundtrip_passes() {
        let vocab = Vocab::default_ascii();
        let model = RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42);
        let bytes = model
            .to_apr_bytes(AprExportQuant::Fp32, "t", "d", "s")
            .expect("apr bytes");
        let reloaded = RecBase::from_apr_bytes(&bytes).expect("reload");
        assert_eq!(model.param_count(), reloaded.param_count());
    }
}
