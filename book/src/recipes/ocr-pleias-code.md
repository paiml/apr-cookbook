# Sovereign Code & Terminal OCR (`pleias-ocr-code-apr`)

Fine-tune [`PleIAs/Pleias-OCR`](https://huggingface.co/PleIAs/Pleias-OCR) `rec_base` (2.80M-parameter `RecFast` Latin line recognizer, MIT license) in **100% pure Rust** (`aprender` + `rayon` + `fontdue`, zero Python, zero `unsafe`) for **monospace code, dark/light terminal screenshots, and TUI frames**, then export native `.apr` v2 (FP32 + INT8) and `strict=True` PyTorch `.safetensors` to Hugging Face ([`paiml/pleias-ocr-code-apr`](https://huggingface.co/paiml/pleias-ocr-code-apr)).

## Quickstart (Zero Python, Rust >= 1.89)

```bash
# 1. Clone apr-cookbook
git clone https://github.com/paiml/apr-cookbook
cd apr-cookbook

# 2. Download the 2.76 MiB INT8 .apr model and CTC vocabulary
curl -fsSLO https://huggingface.co/paiml/pleias-ocr-code-apr/resolve/main/pleias-ocr-code-int8.apr
curl -fsSLO https://huggingface.co/paiml/pleias-ocr-code-apr/resolve/main/vocab.json

# 3. Instant smoke test (auto-discovers sibling vocab.json)
cargo run --release --example pleias_ocr_infer -- \
  --model pleias-ocr-code-int8.apr \
  --text "fn main() -> Result<()> {}" --dark

# 4. Recognize a full multi-line terminal or IDE screenshot PNG
cargo run --release --example pleias_ocr_infer -- \
  --model pleias-ocr-code-int8.apr \
  --image terminal_screenshot.png --multiline
```

## Architecture & Pure-Rust Fine-Tuning (v3)

`RecBase` (`RecFast` `ir1` stem, `d=192`, `10` `Conv1dBlock`s, `LayerNorm`, `2595`-class CTC head):
1. **Freeze** `stem`, `proj`, and `blocks[0..7]` and cache prefix features `[192, T]` in parallel with `rayon`.
2. **Fine-tune** `blocks[7..10]` + `norm` + `head` using numerically stable log-space CTC loss + anchor-regularized AdamW across 2 stages (2,425 total steps).
3. **Gate** publication on strict CER improvement on code/terminal lines **and** `<= 2%` CER regression on general Latin prose. The gate is to be applied to held-out, disjoint splits.

> **Note on the published figures:** the CER figures committed in this repository were measured on weights trained before the Train/Eval split was introduced, so they are not held-out results. They will be replaced after a retrain and re-evaluation on the split.

## Recipes

### 1. Convert `SafeTensors` ↔ `.apr` v2 (FP32 + INT8)

```rust
{{#include ../../../examples/ocr/pleias_ocr_convert.rs}}
```

### 2. Pure-Rust Line & Multi-Line OCR Inference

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
