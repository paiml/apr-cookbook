//! # Recipe: Falsifiable OCR Evaluation & Anti-Forgetting Audit
//!
//! Contract: contracts/recipe-iiur-v1.yaml, contracts/pleias-ocr-code-v1.yaml
//! **Category**: OCR / Evaluation
//! **Isolation Level**: Full (offline deterministic default; real model pair via CLI)
//! **Idempotency**: Guaranteed
//!
//! Compares a baseline `RecBase` model against a fine-tuned `.apr` model (and optional
//! INT8 `.apr` + unseen-font holdout split) on held-out code/terminal lines and general
//! Latin prose. Mined code lines are assigned by a hash of their trimmed text and the built-in
//! code lines by alternating list position, so a code line lands in one split only.
//! The committed figures predate this split and are not held-out
//! results. The Andon-cord gate is enforced as
//! `finetuned_code_cer < base_code_cer && latin_cer_regression <= max_latin_regression`.
//!
//! ## Run Command
//! ```bash
//! cargo run --example pleias_ocr_eval
//! cargo run --release --example pleias_ocr_eval -- \
//!   --base /path/to/rec_base.safetensors \
//!   --finetuned /path/to/pleias-ocr-code-fp32.apr \
//!   --int8 /path/to/pleias-ocr-code-int8.apr \
//!   --vocab /path/to/vocab.json \
//!   --corpus-dir src \
//!   --out receipts/pleias-ocr-code-apr.json
//! ```

use apr_cookbook::ocr::eval::{build_receipt, evaluate_split};
use apr_cookbook::ocr::model::{RecBase, RecBaseConfig};
use apr_cookbook::ocr::synth::{
    builtin_code_terminal_lines, builtin_general_latin_lines, mine_code_lines_split, CorpusSplit,
    FontBank, LineImage, RenderOptions,
};
use apr_cookbook::ocr::Vocab;
use apr_cookbook::prelude::*;
use clap::Parser;
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(name = "pleias_ocr_eval")]
struct Args {
    /// Path to baseline `.apr` or `.safetensors` model.
    #[arg(long)]
    base: Option<PathBuf>,

    /// Path to fine-tuned FP32 `.apr` or `.safetensors` model.
    #[arg(long)]
    finetuned: Option<PathBuf>,

    /// Optional fine-tuned INT8 `.apr` model to benchmark quantization delta directly.
    #[arg(long)]
    int8: Option<PathBuf>,

    /// Path to `vocab.json` or `vocabs.json` (auto-discovered next to `--finetuned` if omitted).
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Optional source directory to mine held-out code lines from.
    #[arg(long)]
    corpus_dir: Option<PathBuf>,

    /// Number of held-out code lines when `--corpus-dir` is set.
    #[arg(long, default_value_t = 120)]
    eval_lines: usize,

    /// Optional JSON path to write the receipt.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Maximum allowed CER regression on general Latin text.
    #[arg(long, default_value_t = 0.02)]
    max_latin_regression: f64,

    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 7000)]
    seed: u64,

    /// Public upstream source label recorded in the receipt (avoids leaking local paths).
    #[arg(
        long,
        default_value = "hf://PleIAs/Pleias-OCR/torch/rec_base.safetensors"
    )]
    upstream_label: String,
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
    if let Some(ref fp) = args.finetuned {
        if let Some(s) = Vocab::discover_sibling(fp) {
            return Vocab::from_json_file(s);
        }
    }
    Ok(Vocab::default_ascii())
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

fn record_int8_and_hashes(
    args: &Args,
    vocab: &Vocab,
    code_split: &[(LineImage, String)],
    unseen_split: &[(LineImage, String)],
    latin_split: &[(LineImage, String)],
    receipt: &mut apr_cookbook::ocr::eval::EvalReceipt,
) -> Result<()> {
    if let Some(ref int8_path) = args.int8 {
        let int8_model = load_model_auto(int8_path)?;
        vocab.validate_for_model(int8_model.config.ncls)?;
        let (int8_m, _) = evaluate_split(&int8_model, code_split, vocab);
        println!(
            "INT8 .apr CER:  {:.4} (hard_char={:.4}, exact={:.1}%)",
            int8_m.cer,
            int8_m.hard_punct_cer,
            int8_m.exact_match_rate * 100.0
        );
        receipt.finetuned_int8_code_metrics = Some(int8_m);
        if !unseen_split.is_empty() {
            let (iu, _) = evaluate_split(&int8_model, unseen_split, vocab);
            println!(
                "INT8 Unseen:    {:.4} (exact={:.1}%)",
                iu.cer,
                iu.exact_match_rate * 100.0
            );
            receipt.finetuned_int8_unseen_metrics = Some(iu);
        }
        let (il, _) = evaluate_split(&int8_model, latin_split, vocab);
        println!("INT8 Latin CER: {:.4}", il.cer);
        receipt.finetuned_int8_latin_metrics = Some(il);
        let bytes = std::fs::read(int8_path)?;
        let name = int8_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("int8.apr")
            .to_string();
        receipt
            .artifact_blake3
            .insert(name, blake3::hash(&bytes).to_hex().to_string());
    }
    if let Some(ref fp_path) = args.finetuned {
        let bytes = std::fs::read(fp_path)?;
        let name = fp_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("fp32.apr")
            .to_string();
        receipt
            .artifact_blake3
            .insert(name, blake3::hash(&bytes).to_hex().to_string());
    }
    Ok(())
}

fn write_receipt_file(out: &Path, receipt: &apr_cookbook::ocr::eval::EvalReceipt) -> Result<()> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(receipt)
        .map_err(|e| CookbookError::Serialization(e.to_string()))?;
    std::fs::write(out, json)?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _ctx = RecipeContext::new("pleias_ocr_eval")?;

    if args.base.is_some() ^ args.finetuned.is_some() {
        return Err(CookbookError::Validation(
            "both --base and --finetuned must be provided together for real evaluation".to_string(),
        ));
    }

    let is_real = args.base.is_some() && args.finetuned.is_some();
    let vocab = resolve_vocab(&args)?;
    let (base_model, ft_model, source_label) =
        if let (Some(ref b), Some(ref f)) = (&args.base, &args.finetuned) {
            let bm = load_model_auto(b)?;
            let fm = load_model_auto(f)?;
            vocab.validate_for_model(bm.config.ncls)?;
            vocab.validate_for_model(fm.config.ncls)?;
            (bm, fm, args.upstream_label.clone())
        } else {
            let m = RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42);
            (m.clone(), m, "synthetic://tiny-test".to_string())
        };

    let bank = if is_real {
        FontBank::discover_system_monospace()
    } else {
        FontBank::bitmap_only()
    };
    let (seen_bank, unseen_bank) = if is_real && bank.len() >= 4 {
        bank.split_unseen(2)
    } else {
        if is_real {
            eprintln!(
                "warning: only {} monospace font(s) discovered (< 4); skipping unseen-font holdout split",
                bank.len()
            );
        }
        (FontBank::bitmap_only(), FontBank::bitmap_only())
    };
    let eval_bank = if seen_bank.is_empty() {
        &bank
    } else {
        &seen_bank
    };
    let prop_bank = if is_real {
        FontBank::discover_system_proportional()
    } else {
        FontBank::bitmap_only()
    };
    let latin_bank = if prop_bank.is_empty() {
        eval_bank
    } else {
        &prop_bank
    };

    let code_lines = if is_real {
        let mut lines: Vec<String> = builtin_code_terminal_lines()
            .into_iter()
            .step_by(2)
            .collect();
        if let Some(ref cdir) = args.corpus_dir {
            let mined = mine_code_lines_split(cdir, args.eval_lines, args.seed, CorpusSplit::Eval);
            lines.extend(mined);
            lines.truncate(args.eval_lines);
        }
        lines
    } else {
        vec!["fn main() -> ()".to_string(), "cargo test".to_string()]
    };
    // Strictly held-out general Latin prose lines (skip first 8 used as training anchors).
    let latin_lines: Vec<String> = if is_real {
        builtin_general_latin_lines().into_iter().skip(8).collect()
    } else {
        vec!["The quick brown fox.".to_string()]
    };

    let code_split = render_split(eval_bank, &code_lines, args.seed, is_real);
    let latin_split = render_split(latin_bank, &latin_lines, args.seed + 1000, false);

    let (base_code, base_preds) = evaluate_split(&base_model, &code_split, &vocab);
    let (ft_code, ft_preds) = evaluate_split(&ft_model, &code_split, &vocab);
    let (base_latin, _) = evaluate_split(&base_model, &latin_split, &vocab);
    let (ft_latin, _) = evaluate_split(&ft_model, &latin_split, &vocab);

    let mut receipt = build_receipt(
        "paiml/pleias-ocr-code-apr",
        &source_label,
        base_code,
        ft_code,
        base_latin,
        ft_latin,
        args.max_latin_regression,
        &code_split,
        &base_preds,
        &ft_preds,
    );

    receipt.seen_fonts = eval_bank.font_names();
    receipt.unseen_fonts = unseen_bank.font_names();
    receipt.latin_fonts = latin_bank.font_names();

    let unseen_split = if unseen_bank.is_empty() {
        Vec::new()
    } else {
        let split = render_split(
            &unseen_bank,
            &code_lines[..code_lines.len().min(60)],
            args.seed + 2000,
            is_real,
        );
        let (ub, _) = evaluate_split(&base_model, &split, &vocab);
        let (uf, _) = evaluate_split(&ft_model, &split, &vocab);
        println!(
            "Unseen Fonts:   {:.4} -> {:.4} (exact {:.1}% -> {:.1}%)",
            ub.cer,
            uf.cer,
            ub.exact_match_rate * 100.0,
            uf.exact_match_rate * 100.0
        );
        receipt.unseen_font_base_metrics = Some(ub);
        receipt.unseen_font_ft_metrics = Some(uf);
        split
    };

    record_int8_and_hashes(
        &args,
        &vocab,
        &code_split,
        &unseen_split,
        &latin_split,
        &mut receipt,
    )?;

    println!(
        "Code CER:       {:.4} -> {:.4} (delta {:+.4}, exact {:.1}% -> {:.1}%)",
        receipt.base_code_metrics.cer,
        receipt.finetuned_code_metrics.cer,
        receipt.code_cer_delta,
        receipt.base_code_metrics.exact_match_rate * 100.0,
        receipt.finetuned_code_metrics.exact_match_rate * 100.0,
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
        write_receipt_file(out, &receipt)?;
    }

    if is_real && !receipt.gate_passed {
        return Err(CookbookError::Validation(format!(
            "Publish gate FAILED: code_cer_delta={:+.4}, latin_regression={:.4}",
            receipt.code_cer_delta, receipt.latin_cer_regression
        )));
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
