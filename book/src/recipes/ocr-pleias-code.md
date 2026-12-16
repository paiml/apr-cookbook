# Sovereign Code & Terminal OCR (`pleias-ocr-code-apr`)

Fine-tune [`PleIAs/Pleias-OCR`](https://huggingface.co/PleIAs/Pleias-OCR) `rec_base` (2.79M-parameter `RecFast` Latin line recognizer, MIT license) in **100% pure Rust** (`aprender` + `rayon` + `fontdue`, zero Python, zero `unsafe`) for **monospace code, terminal, and TUI screenshots**, then export native `.apr` v2 (FP32 + INT8) and merged `.safetensors` for Hugging Face (`paiml/pleias-ocr-code-apr`) and `interactive.paiml.com`.

## Problem Statement

Generic prose OCR models systematically corrupt source code and terminal screenshots:
- Turning ASCII arrows `->` into Unicode `→` (breaking compilation)
- Dropping nested brackets like `<()>` → `<)>`
- Confusing `0`/`O`, `1`/`l`/`I`, `::`, `=>`, `&mut`, and dark-mode terminal themes

## Architecture & Pure-Rust Fine-Tuning

`RecBase` (`RecFast` `ir1` stem, `d=192`, `10` `Conv1dBlock`s, `LayerNorm`, `2595`-class CTC head):
1. **Freeze** the lower visual stem (`stem`, `proj`, `blocks[0..8]`) and cache prefix features `[192, T]` in parallel with `rayon`.
2. **Fine-tune** `blocks[8..10]` + `norm` + `head` using numerically stable log-space CTC loss + AdamW + L2 anchor regularization toward base weights.
3. **Gate** publication on strict CER improvement on held-out code/terminal lines **and** `<= 2%` CER regression on general Latin prose.

## Recipes

### 1. Convert `SafeTensors` ↔ `.apr` v2 (FP32 + INT8)

```rust
{{#include ../../../examples/ocr/pleias_ocr_convert.rs}}
```

### 2. Pure-Rust Line OCR Inference

```rust
{{#include ../../../examples/ocr/pleias_ocr_infer.rs}}
```

### 3. Frozen-Stem CTC Fine-Tuning

```rust
{{#include ../../../examples/ocr/pleias_ocr_finetune.rs}}
```

### 4. Falsifiable CER & Anti-Forgetting Evaluation

```rust
{{#include ../../../examples/ocr/pleias_ocr_eval.rs}}
```
