//! # Recipe: Sovereign Pure-Rust CTC Fine-Tuning of Pleias-OCR `rec_base`
//!
//! Contract: contracts/recipe-iiur-v1.yaml, contracts/pleias-ocr-code-v1.yaml
//! **Category**: OCR / Fine-Tuning
//! **Isolation Level**: Full (offline deterministic default; real 2.79M training via CLI)
//! **Idempotency**: Guaranteed
//!
//! Fine-tunes `PleIAs/Pleias-OCR` `rec_base` (2.79M params, MIT) in 100% pure Rust on
//! synthetic code, terminal, and TUI lines rendered across monospace fonts and dark/light
//! themes. Freezes the lower visual stem + early blocks, caches frozen prefix features in
//! parallel with `rayon`, optimizes the top `Conv1dBlock`s + `LayerNorm` + CTC `head` with
//! AdamW + L2 anchor regularization (anti-forgetting), evaluates CER/WER/hard-punctuation
//! + general-Latin control, and exports `.apr` (FP32 + INT8) and merged `.safetensors`.
//!
//! ## Run Command
//! ```bash
//! # Offline deterministic IIUR smoke test
//! cargo run --example pleias_ocr_finetune
//!
//! # Real 2.79M Pleias-OCR fine-tuning run
//! cargo run --release --example pleias_ocr_finetune -- \
//!   --base-weights /path/to/rec_base.safetensors \
//!   --vocab /path/to/vocabs.json \
//!   --corpus-dir . \
//!   --out-dir /path/to/release \
//!   --receipt receipts/pleias-ocr-code-apr.json
//! ```

use apr_cookbook::ocr::eval::{build_receipt, evaluate_split};
use apr_cookbook::ocr::finetune::{cache_prefix_features, finetune_tail, FinetuneConfig};
use apr_cookbook::ocr::model::{AprExportQuant, RecBase, RecBaseConfig};
use apr_cookbook::ocr::synth::{
    builtin_code_terminal_lines, builtin_general_latin_lines, mine_code_lines_split, CorpusSplit,
    FontBank, LineImage, RenderOptions,
};
use apr_cookbook::ocr::Vocab;
use apr_cookbook::prelude::*;
use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "pleias_ocr_finetune")]
struct Args {
    /// Path to upstream `rec_base.safetensors` or `.apr` (omit for offline deterministic test).
    #[arg(long)]
    base_weights: Option<PathBuf>,

    /// Path to `vocabs.json` or `vocab.json`.
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Source directory to mine code lines from.
    #[arg(long, default_value = "src")]
    corpus_dir: PathBuf,

    /// Output directory for FP32 `.apr`, INT8 `.apr`, `.safetensors`, `config.json`, `vocab.json`.
    #[arg(long)]
    out_dir: Option<PathBuf>,

    /// Optional JSON path to write the `EvalReceipt`.
    #[arg(long)]
    receipt: Option<PathBuf>,

    /// Number of leading Conv1dBlocks to freeze.
    #[arg(long, default_value_t = 8)]
    freeze_blocks: usize,

    /// Number of training epochs.
    #[arg(long, default_value_t = 6)]
    epochs: usize,

    /// Mini-batch size.
    #[arg(long, default_value_t = 16)]
    batch_size: usize,

    /// Number of synthetic training lines to render.
    #[arg(long, default_value_t = 600)]
    train_lines: usize,

    /// Number of held-out code/terminal evaluation lines.
    #[arg(long, default_value_t = 120)]
    eval_lines: usize,

    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 3e-4)]
    lr: f32,

    /// Anchor regularization strength toward base weights (anti-forgetting).
    #[arg(long, default_value_t = 1e-3)]
    anchor_lambda: f32,

    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn load_model_auto(path: &std::path::Path) -> Result<RecBase> {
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

fn render_dataset(
    bank: &FontBank,
    texts: &[String],
    seed_base: u64,
    degrade: bool,
) -> Vec<(LineImage, String)> {
    texts
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let opts = RenderOptions {
                dark_theme: i % 2 == 1,
                apply_degradation: degrade,
                ..Default::default()
            };
            let img = bank.render_line(text, &opts, seed_base + i as u64);
            (img, text.clone())
        })
        .collect()
}

fn build_text_splits(args: &Args, is_real: bool) -> (Vec<String>, Vec<String>, Vec<String>) {
    if !is_real {
        return (
            vec![
                "fn main() -> Result<()>".to_string(),
                "let x = 0x10;".to_string(),
                "cargo test --all-features".to_string(),
                "assert_eq!(a, b);".to_string(),
            ],
            vec!["fn main() -> ()".to_string(), "let x = 0;".to_string()],
            vec!["The quick brown fox.".to_string()],
        );
    }
    let mined_eval = mine_code_lines_split(
        &args.corpus_dir,
        args.eval_lines,
        args.seed,
        CorpusSplit::Eval,
    );
    let mined_train = mine_code_lines_split(
        &args.corpus_dir,
        args.train_lines,
        args.seed,
        CorpusSplit::Train,
    );
    let curated = builtin_code_terminal_lines();
    let mut eval_code: Vec<String> = curated.iter().step_by(2).cloned().collect();
    eval_code.extend(mined_eval);
    eval_code.truncate(args.eval_lines);

    let mut train_code: Vec<String> = curated.iter().skip(1).step_by(2).cloned().collect();
    train_code.extend(mined_train);
    let latin_all = builtin_general_latin_lines();
    for l in latin_all.iter().take(8) {
        train_code.push(l.clone());
    }
    train_code.truncate(args.train_lines);

    let eval_latin: Vec<String> = latin_all.into_iter().skip(8).collect();
    (train_code, eval_code, eval_latin)
}

fn export_and_verify_release(
    ft_model: &RecBase,
    vocab: &Vocab,
    out_dir: &std::path::Path,
    eval_code_samples: &[(LineImage, String)],
    receipt: &mut apr_cookbook::ocr::eval::EvalReceipt,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let fp32_apr = out_dir.join("pleias-ocr-code-fp32.apr");
    let int8_apr = out_dir.join("pleias-ocr-code-int8.apr");
    let st_path = out_dir.join("model.safetensors");
    let cfg_path = out_dir.join("config.json");
    let vocab_path = out_dir.join("vocab.json");

    ft_model.save_apr(
        &fp32_apr,
        AprExportQuant::Fp32,
        "pleias-ocr-code-apr-fp32",
        "Pleias-OCR rec_base (2.79M) fine-tuned in pure Rust for code, terminal, and TUI OCR (FP32)",
        "hf://PleIAs/Pleias-OCR/torch/rec_base.safetensors",
    )?;
    ft_model.save_apr(
        &int8_apr,
        AprExportQuant::Int8,
        "pleias-ocr-code-apr-int8",
        "Pleias-OCR rec_base (2.79M) fine-tuned in pure Rust for code, terminal, and TUI OCR (INT8/Q8)",
        "hf://PleIAs/Pleias-OCR/torch/rec_base.safetensors",
    )?;
    ft_model.save_safetensors(&st_path)?;
    std::fs::write(
        &cfg_path,
        serde_json::to_string_pretty(&ft_model.config)
            .map_err(|e| CookbookError::Serialization(e.to_string()))?,
    )?;
    std::fs::write(&vocab_path, vocab.to_json_string()?)?;

    let int8_reloaded = RecBase::load_apr(&int8_apr)?;
    let (int8_code_m, _) = evaluate_split(&int8_reloaded, eval_code_samples, vocab);
    println!(
        "INT8 .apr | code CER={:.4} hard_punct_CER={:.4} exact={:.1}%",
        int8_code_m.cer,
        int8_code_m.hard_punct_cer,
        int8_code_m.exact_match_rate * 100.0
    );
    receipt.finetuned_int8_code_metrics = Some(int8_code_m);

    for (fname, path) in [
        ("pleias-ocr-code-fp32.apr", &fp32_apr),
        ("pleias-ocr-code-int8.apr", &int8_apr),
        ("model.safetensors", &st_path),
        ("config.json", &cfg_path),
        ("vocab.json", &vocab_path),
    ] {
        let bytes = std::fs::read(path)?;
        receipt
            .artifact_blake3
            .insert(fname.to_string(), blake3::hash(&bytes).to_hex().to_string());
    }
    Ok(())
}

fn write_receipt_if_requested(
    path: Option<&PathBuf>,
    receipt: &apr_cookbook::ocr::eval::EvalReceipt,
) -> Result<()> {
    let Some(rpath) = path else {
        return Ok(());
    };
    if let Some(parent) = rpath.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(
        rpath,
        serde_json::to_string_pretty(receipt)
            .map_err(|e| CookbookError::Serialization(e.to_string()))?,
    )?;
    println!("Wrote EvalReceipt: {}", rpath.display());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let ctx = RecipeContext::new("pleias_ocr_finetune")?;
    let t_start = Instant::now();

    let is_real = args.base_weights.is_some();
    let vocab = if let Some(ref p) = args.vocab {
        Vocab::from_json_file(p)?
    } else if let Some(ref bw) = args.base_weights {
        if let Some(sibling) = Vocab::discover_sibling(bw) {
            Vocab::from_json_file(sibling)?
        } else {
            Vocab::default_ascii()
        }
    } else {
        Vocab::default_ascii()
    };
    let base_model = match args.base_weights {
        Some(ref p) => {
            let m = load_model_auto(p)?;
            vocab.validate_for_model(m.config.ncls)?;
            m
        }
        None => RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), args.seed),
    };

    let bank = if is_real {
        FontBank::discover_system_monospace()
    } else {
        FontBank::bitmap_only()
    };
    let (train_bank, unseen_bank) = if is_real && bank.len() >= 4 {
        bank.split_unseen(2)
    } else {
        (FontBank::bitmap_only(), FontBank::bitmap_only())
    };
    let active_train_bank = if train_bank.is_empty() {
        &bank
    } else {
        &train_bank
    };
    println!(
        "Loaded RecBase ({} params, {} blocks) | train_fonts={} {:?} | unseen_fonts={} {:?}",
        base_model.param_count(),
        base_model.config.nblocks,
        active_train_bank.len(),
        active_train_bank.font_names(),
        unseen_bank.len(),
        unseen_bank.font_names(),
    );

    let (train_texts, eval_code_texts, eval_latin_texts) = build_text_splits(&args, is_real);
    let train_samples = render_dataset(active_train_bank, &train_texts, args.seed * 1000, is_real);
    let eval_code_samples = render_dataset(
        active_train_bank,
        &eval_code_texts,
        args.seed * 2000,
        is_real,
    );
    let eval_latin_samples = render_dataset(&bank, &eval_latin_texts, args.seed * 3000, false);
    let unseen_samples = if unseen_bank.is_empty() {
        Vec::new()
    } else {
        render_dataset(
            &unseen_bank,
            &eval_code_texts[..eval_code_texts.len().min(60)],
            args.seed * 4000,
            is_real,
        )
    };

    let (base_code_m, base_code_preds) = evaluate_split(&base_model, &eval_code_samples, &vocab);
    let (base_latin_m, _) = evaluate_split(&base_model, &eval_latin_samples, &vocab);
    println!(
        "Baseline  | code CER={:.4} hard_punct_CER={:.4} exact={:.1}% | latin CER={:.4}",
        base_code_m.cer,
        base_code_m.hard_punct_cer,
        base_code_m.exact_match_rate * 100.0,
        base_latin_m.cer,
    );

    let freeze = if is_real {
        args.freeze_blocks.min(base_model.config.nblocks)
    } else {
        1
    };
    let t_cache = Instant::now();
    let cached = cache_prefix_features(&base_model, &train_samples, &vocab, freeze);
    println!(
        "Cached {} frozen-stem feature sequences (freeze_blocks={}) in {:.2}s",
        cached.len(),
        freeze,
        t_cache.elapsed().as_secs_f64()
    );

    let mut ft_model = base_model.clone();
    let ft_cfg = FinetuneConfig {
        freeze_blocks: freeze,
        epochs: if is_real { args.epochs } else { 5 },
        batch_size: if is_real { args.batch_size } else { 4 },
        learning_rate: if is_real { args.lr } else { 5e-3 },
        min_lr: if is_real { args.lr * 0.1 } else { 1e-3 },
        anchor_lambda: args.anchor_lambda,
        max_grad_norm: 5.0,
        seed: args.seed,
    };

    let t_train = Instant::now();
    let report = finetune_tail(&mut ft_model, &cached, &ft_cfg);
    println!(
        "Fine-tune | loss {:.4} -> {:.4} ({} steps in {:.2}s)",
        report.loss_initial,
        report.loss_final,
        report.total_steps,
        t_train.elapsed().as_secs_f64()
    );
    if !report.loss_decreased() {
        return Err(CookbookError::Validation(format!(
            "falsifier broke: CTC loss did not decrease ({} -> {})",
            report.loss_initial, report.loss_final
        )));
    }

    let (ft_code_m, ft_code_preds) = evaluate_split(&ft_model, &eval_code_samples, &vocab);
    let (ft_latin_m, _) = evaluate_split(&ft_model, &eval_latin_samples, &vocab);
    println!(
        "Finetuned | code CER={:.4} hard_punct_CER={:.4} exact={:.1}% | latin CER={:.4}",
        ft_code_m.cer,
        ft_code_m.hard_punct_cer,
        ft_code_m.exact_match_rate * 100.0,
        ft_latin_m.cer,
    );

    let mut receipt = build_receipt(
        "paiml/pleias-ocr-code-apr",
        "hf://PleIAs/Pleias-OCR/torch/rec_base.safetensors",
        base_code_m,
        ft_code_m,
        base_latin_m,
        ft_latin_m,
        0.02,
        &eval_code_samples,
        &base_code_preds,
        &ft_code_preds,
    );

    if !unseen_samples.is_empty() {
        let (ub, _) = evaluate_split(&base_model, &unseen_samples, &vocab);
        let (uf, _) = evaluate_split(&ft_model, &unseen_samples, &vocab);
        println!(
            "UnseenFonts | base CER={:.4} -> finetuned CER={:.4} (exact {:.1}% -> {:.1}%)",
            ub.cer,
            uf.cer,
            ub.exact_match_rate * 100.0,
            uf.exact_match_rate * 100.0
        );
        receipt.unseen_font_base_metrics = Some(ub);
        receipt.unseen_font_ft_metrics = Some(uf);
    }

    let out_dir = args.out_dir.unwrap_or_else(|| ctx.path("release"));
    export_and_verify_release(
        &ft_model,
        &vocab,
        &out_dir,
        &eval_code_samples,
        &mut receipt,
    )?;
    write_receipt_if_requested(args.receipt.as_ref(), &receipt)?;

    println!(
        "Gate status: {} (code_cer_delta={:+.4}, latin_regression={:.4}, total={:.2}s)",
        if receipt.gate_passed { "PASS" } else { "FAIL" },
        receipt.code_cer_delta,
        receipt.latin_cer_regression,
        t_start.elapsed().as_secs_f64(),
    );

    if is_real && !receipt.gate_passed {
        return Err(CookbookError::Validation(format!(
            "Andon cord tripped: code_cer_delta={:+.4}, latin_regression={:.4}",
            receipt.code_cer_delta, receipt.latin_cer_regression
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_finetune_smoke_decreases_loss() {
        let vocab = Vocab::default_ascii();
        let mut model = RecBase::random_init(RecBaseConfig::tiny_test(vocab.num_classes()), 42);
        let bank = FontBank::bitmap_only();
        let texts = vec!["fn main() -> ()".to_string(), "cargo test".to_string()];
        let samples = render_dataset(&bank, &texts, 100, false);
        let cached = cache_prefix_features(&model, &samples, &vocab, 1);
        let cfg = FinetuneConfig {
            freeze_blocks: 1,
            epochs: 5,
            batch_size: 2,
            learning_rate: 5e-3,
            min_lr: 1e-3,
            anchor_lambda: 1e-4,
            max_grad_norm: 5.0,
            seed: 42,
        };
        let r = finetune_tail(&mut model, &cached, &cfg);
        assert!(r.loss_decreased());
    }
}
