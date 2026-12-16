//! # Recipe: Falsifiable OCR Evaluation & Anti-Forgetting Audit
//!
//! Contract: contracts/recipe-iiur-v1.yaml, contracts/pleias-ocr-code-v1.yaml
//! **Category**: OCR / Evaluation
//! **Isolation Level**: Full (offline deterministic default; real model pair via CLI)
//! **Idempotency**: Guaranteed
//!
//! Compares a baseline `RecBase` model against a fine-tuned `.apr` model on held-out
//! code/terminal/TUI lines and general Latin prose, enforcing the Popperian Andon-cord
//! gate (`finetuned_code_cer < base_code_cer && latin_cer_regression <= 0.02`).
//!
//! ## Run Command
//! ```bash
//! cargo run --example pleias_ocr_eval
//! cargo run --release --example pleias_ocr_eval -- \
//!   --base /path/to/rec_base.safetensors \
//!   --finetuned /path/to/pleias-ocr-code-fp32.apr \
//!   --vocab /path/to/vocab.json \
//!   --out receipts/pleias-ocr-code-apr.json
//! ```

use apr_cookbook::ocr::eval::{build_receipt, evaluate_split};
use apr_cookbook::ocr::model::{RecBase, RecBaseConfig};
use apr_cookbook::ocr::synth::{
    builtin_code_terminal_lines, builtin_general_latin_lines, FontBank, LineImage, RenderOptions,
};
use apr_cookbook::ocr::Vocab;
use apr_cookbook::prelude::*;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "pleias_ocr_eval")]
struct Args {
    /// Path to baseline `.apr` or `.safetensors` model.
    #[arg(long)]
    base: Option<PathBuf>,

    /// Path to fine-tuned `.apr` or `.safetensors` model.
    #[arg(long)]
    finetuned: Option<PathBuf>,

    /// Path to `vocab.json` or `vocabs.json`.
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Optional JSON path to write the receipt.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Maximum allowed CER regression on general Latin text.
    #[arg(long, default_value_t = 0.02)]
    max_latin_regression: f64,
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

fn render_split(
    bank: &FontBank,
    lines: &[String],
    seed: u64,
    degrade: bool,
) -> Vec<(LineImage, String)> {
    lines
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let img = bank.render_line(
                s,
                &RenderOptions {
                    dark_theme: i % 2 == 1,
                    apply_degradation: degrade,
                    ..Default::default()
                },
                seed + i as u64,
            );
            (img, s.clone())
        })
        .collect()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _ctx = RecipeContext::new("pleias_ocr_eval")?;

    let is_real = args.base.is_some() && args.finetuned.is_some();
    let vocab = match args.vocab {
        Some(ref p) => Vocab::from_json_file(p)?,
        None => Vocab::default_ascii(),
    };
    let (base_model, ft_model) = if let (Some(ref b), Some(ref f)) = (args.base, args.finetuned) {
        (load_model_auto(b)?, load_model_auto(f)?)
    } else {
        let m = RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42);
        (m.clone(), m)
    };

    let bank = if is_real {
        FontBank::discover_system_monospace()
    } else {
        FontBank::bitmap_only()
    };
    let code_lines = if is_real {
        builtin_code_terminal_lines()
    } else {
        vec!["fn main() -> ()".to_string(), "cargo test".to_string()]
    };
    let latin_lines = if is_real {
        builtin_general_latin_lines()
    } else {
        vec!["The quick brown fox.".to_string()]
    };

    let code_split = render_split(&bank, &code_lines, 7000, is_real);
    let latin_split = render_split(&bank, &latin_lines, 8000, false);

    let (base_code, base_preds) = evaluate_split(&base_model, &code_split, &vocab);
    let (ft_code, ft_preds) = evaluate_split(&ft_model, &code_split, &vocab);
    let (base_latin, _) = evaluate_split(&base_model, &latin_split, &vocab);
    let (ft_latin, _) = evaluate_split(&ft_model, &latin_split, &vocab);

    let receipt = build_receipt(
        "paiml/pleias-ocr-code-apr",
        "hf://PleIAs/Pleias-OCR/torch/rec_base.safetensors",
        base_code,
        ft_code,
        base_latin,
        ft_latin,
        args.max_latin_regression,
        &code_split,
        &base_preds,
        &ft_preds,
    );

    println!(
        "Code CER:       {:.4} -> {:.4} (delta {:+.4})",
        receipt.base_code_metrics.cer, receipt.finetuned_code_metrics.cer, receipt.code_cer_delta
    );
    println!(
        "Hard Punct CER: {:.4} -> {:.4} (delta {:+.4})",
        receipt.base_code_metrics.hard_punct_cer,
        receipt.finetuned_code_metrics.hard_punct_cer,
        receipt.hard_punct_cer_delta
    );
    println!(
        "Latin CER:      {:.4} -> {:.4} (regression {:.4} <= {:.4})",
        receipt.base_latin_metrics.cer,
        receipt.finetuned_latin_metrics.cer,
        receipt.latin_cer_regression,
        receipt.max_allowed_latin_regression
    );
    println!(
        "Publish Gate:   {}",
        if receipt.gate_passed { "PASS" } else { "FAIL" }
    );

    if let Some(ref out) = args.out {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(
            out,
            serde_json::to_string_pretty(&receipt)
                .map_err(|e| CookbookError::Serialization(e.to_string()))?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_eval_runs_deterministically() {
        let vocab = Vocab::default_ascii();
        let m = RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42);
        let bank = FontBank::bitmap_only();
        let split = render_split(&bank, &["fn main()".to_string()], 1, false);
        let (a, pa) = evaluate_split(&m, &split, &vocab);
        let (b, pb) = evaluate_split(&m, &split, &vocab);
        assert_eq!(a.cer, b.cer);
        assert_eq!(pa, pb);
    }
}
