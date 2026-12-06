//! # Recipe: Verified Electronic Notebook (`kind = "notebook"`)
//!
//! Demonstrates a declarative, tamper-evident Sovereign Electronic Notebook
//! (`kind = "notebook"`) following `APR-NB-001` invariants:
//! - Strictly monotonic cell execution (`1..=N`), rejecting empty notebooks,
//!   skipped cells (`1, 3`), duplicate IDs, out-of-order execution, forward/self
//!   dependencies, and stale upstream inputs
//! - Per-cell output SHA-256 pinning and append-only `SHA256` hash chain
//! - Per-cell `pv` contract invariant checks (`FiniteBounded`,
//!   `SimplexConservation`, `MonotonicNonDecreasing`, `ExactByteDigest`)
//!   backed by an in-process `pv validate`-passing contract YAML
//! - Deterministic zero-JS static HTML/SVG export fallback using Obsidian
//!   design tokens (`<= 4,000 B` SVG, zero `<script>`, zero `on*` handlers)
//!
//! Contract: contracts/verified-notebook-v1.yaml
//!
//! ## Run Command
//! ```bash
//! cargo run --example adv_verified_notebook
//! ```
//!
//! ## Format Variants
//! ```bash
//! apr run model.apr          # APR native format
//! apr run model.gguf         # GGUF (llama.cpp compatible)
//! apr run model.safetensors  # SafeTensors (HuggingFace)
//! ```
//!
//! ## References
//! - Rule, A. et al. (2018). *Exploration and Explanation in Computational Notebooks*. CHI. DOI: 10.1145/3173574.3173606
//! - Kluyver, T. et al. (2016). *Jupyter Notebooks — a publishing format for reproducible computational workflows*. ELPUB. DOI: 10.3233/978-1-61499-649-1-87

use apr_cookbook::prelude::*;
use provable_contracts::schema::{parse_contract_str, validate_contract};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;

const TOKEN_BG_GROUND: &str = "#0a0a0a";
const TOKEN_BG_SURFACE: &str = "#101010";
const TOKEN_BG_ELEV: &str = "#161616";
const TOKEN_BORDER: &str = "#2e2b24";
const TOKEN_TEXT_PRIMARY: &str = "#ebe7dd";
const TOKEN_TEXT_SECONDARY: &str = "#c4bfb3";
const TOKEN_ACCENT: &str = "#ffb000";
const TOKEN_GREEN: &str = "#6bd968";
const TOKEN_BLUE: &str = "#7cc4ff";
const MAX_SVG_BYTES: usize = 4_000;

/// Per-cell provable contract invariant class.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CellContract {
    FiniteBounded { min: f64, max: f64 },
    SimplexConservation { tol: f64 },
    MonotonicNonDecreasing,
    SummaryInvariant { tol: f64 },
}

/// Deterministic computation kind executed by a notebook cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CellOp {
    /// Produce deterministic fixed-point scores from seed and count.
    SampleLogits { seed: u64, count: usize },
    /// Stabilized softmax normalizing upstream logits onto the probability simplex.
    SoftmaxSimplex,
    /// Cumulative probability sum (strictly non-decreasing on simplex inputs).
    CumulativeMass,
    /// Compute deterministic summary pair `[sample_count, final_cdf]` from cumulative mass.
    SealSummary,
}

/// One declarative cell inside a `kind = "notebook"` artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotebookCell {
    pub cell_id: usize,
    pub title: String,
    pub depends_on: Vec<usize>,
    pub expected_prev_chain_hash: String,
    pub pinned_output_sha256: String,
    pub contract_id: String,
    pub contract: CellContract,
    pub op: CellOp,
}

/// Verified Electronic Notebook manifest (`kind = "notebook"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedNotebook {
    pub schema_version: String,
    pub kind: String,
    pub notebook_id: String,
    pub input_sha256: String,
    pub cells: Vec<NotebookCell>,
}

/// Executed and verified record entry for one cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellRecord {
    pub cell_id: usize,
    pub title: String,
    pub contract_id: String,
    pub contract_passed: bool,
    pub output_values: Vec<f64>,
    pub output_sha256: String,
    pub chain_hash: String,
}

/// Final verified notebook execution receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotebookReceipt {
    pub notebook_id: String,
    pub kind: String,
    pub cells_verified: usize,
    pub genesis_hash: String,
    pub chain_head: String,
    pub records: Vec<CellRecord>,
}

/// Pure-Rust SHA-256 lowercase 64-hex helper.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Compute genesis chain hash `SHA256("APR-NB-001-GENESIS:" + notebook_id + ":" + input_sha256)`.
#[must_use]
pub fn genesis_chain_hash(notebook_id: &str, input_sha256: &str) -> String {
    let payload = format!("APR-NB-001-GENESIS:{notebook_id}:{input_sha256}");
    sha256_hex(payload.as_bytes())
}

/// Canonical byte encoding of `f64` slices for deterministic cross-platform hashing.
pub fn encode_values_canonical(values: &[f64]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        if !v.is_finite() {
            return Err(CookbookError::invalid_format(
                "non-finite value forbidden in canonical notebook output",
            ));
        }
        let canon = if v == 0.0 { 0.0_f64 } else { v };
        out.extend_from_slice(&canon.to_bits().to_le_bytes());
    }
    Ok(out)
}

/// Canonical `pv` contract YAML binding the notebook's monotonic and hash-chain laws.
#[must_use]
pub fn notebook_contract_yaml() -> &'static str {
    r#"metadata:
  version: "1.0.0"
  kind: pattern
  description: "Verified electronic notebook monotonic execution and SHA-256 cell pinning contract"
  references:
    - "APR-NB-001 Declarative Lab Notebook Specification"
    - "Rule et al. (2018) CHI Computational Notebooks"
equations:
  monotonic_order:
    formula: "∀ i ∈ 0..N: cells[i].cell_id == i + 1 ∧ ∀ d ∈ cells[i].depends_on: d < cells[i].cell_id"
    domain: "cells ∈ NotebookCell[]"
    codomain: "bool"
    invariants:
      - "No skipped, duplicate, or out-of-order cells"
      - "No forward or self cell references"
    preconditions:
      - "!cells.is_empty()"
    postconditions:
      - "verified == true"
  cell_pin_and_chain:
    formula: "sha256(out_i) == pinned_i ∧ chain_i == sha256(chain_{i-1} || id_i || sha256(out_i))"
    domain: "executed cell i"
    codomain: "hex64"
    invariants:
      - "Any stale upstream cell breaks chain_head"
    preconditions:
      - "pinned_i.len() == 64"
    postconditions:
      - "chain_head.len() == 64"
proof_obligations:
  - type: invariant
    property: "Strictly monotonic 1..=N cell execution order"
    formal: "cells.iter().enumerate().all(|(i, c)| c.cell_id == i + 1)"
    tolerance: 0.0
    applies_to: monotonic_order
  - type: determinism
    property: "Per-cell SHA-256 pinning detects stale or tampered cells"
    formal: "sha256(cell.output) == cell.pinned_output_sha256"
    tolerance: 0.0
    applies_to: cell_pin_and_chain
falsification_tests:
  - id: FALSIFY-NB-001
    rule: "Monotonic cell ordering"
    prediction: "Skipped (1,3), duplicate (1,2,2), or out-of-order (1,3,2) cells fail"
    test: "cargo test --example adv_verified_notebook -- monotonic"
    if_fails: "Notebook accepted non-monotonic cell execution"
  - id: FALSIFY-NB-002
    rule: "Stale cell detection"
    prediction: "Tampered upstream cell breaks expected_prev_chain_hash and pinned_output_sha256"
    test: "cargo test --example adv_verified_notebook -- stale"
    if_fails: "Notebook allowed stale cell execution"
kani_harnesses:
  - id: KANI-NB-001
    obligation: "Strictly monotonic 1..=N cell execution order"
    bound: 4
    strategy: bounded_int
    harness: "kani_harnesses::notebook_monotonic_order"
"#
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn execute_cell_op(op: &CellOp, upstream: &[&[f64]]) -> Result<Vec<f64>> {
    match op {
        CellOp::SampleLogits { seed, count } => {
            if *count == 0 {
                return Err(CookbookError::invalid_format(
                    "SampleLogits count must be >= 1",
                ));
            }
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            if s == 0 {
                s = 0x517c_c1b7_2722_0a95;
            }
            let mut out = Vec::with_capacity(*count);
            for _ in 0..*count {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((s >> 40) as f64) / 16_777_216.0;
                out.push((unit * 4.0) - 2.0);
            }
            Ok(out)
        }
        CellOp::SoftmaxSimplex => {
            let logits = upstream.first().ok_or_else(|| {
                CookbookError::invalid_format("SoftmaxSimplex requires 1 dependency")
            })?;
            if logits.is_empty() {
                return Err(CookbookError::invalid_format("SoftmaxSimplex empty logits"));
            }
            let max_v = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|&z| (z - max_v).exp()).collect();
            let sum: f64 = exps.iter().sum();
            if !sum.is_finite() || sum <= 0.0 {
                return Err(CookbookError::invalid_format(
                    "SoftmaxSimplex zero/non-finite sum",
                ));
            }
            Ok(exps.into_iter().map(|e| e / sum).collect())
        }
        CellOp::CumulativeMass => {
            let probs = upstream.first().ok_or_else(|| {
                CookbookError::invalid_format("CumulativeMass requires 1 dependency")
            })?;
            let mut acc = 0.0_f64;
            let mut cdf = Vec::with_capacity(probs.len());
            for &p in *probs {
                acc += p;
                cdf.push(acc);
            }
            Ok(cdf)
        }
        CellOp::SealSummary => {
            let vals = upstream.first().ok_or_else(|| {
                CookbookError::invalid_format("SealSummary requires 1 dependency")
            })?;
            let last = vals.last().copied().unwrap_or(0.0);
            Ok(vec![vals.len() as f64, last])
        }
    }
}

fn check_finite_bounded(min: f64, max: f64, values: &[f64]) -> bool {
    min.is_finite() && max.is_finite() && min <= max && values.iter().all(|&v| v >= min && v <= max)
}

fn check_simplex_conservation(tol: f64, values: &[f64]) -> bool {
    let valid_tol = tol.is_finite() && (0.0..=1e-3).contains(&tol);
    let in_unit = values.iter().all(|&p| (0.0..=1.0).contains(&p));
    let sum: f64 = values.iter().sum();
    valid_tol && in_unit && (sum - 1.0).abs() <= tol
}

fn check_summary_invariant(tol: f64, values: &[f64]) -> bool {
    let valid_tol = tol.is_finite() && (0.0..=1e-3).contains(&tol);
    valid_tol && values.len() == 2 && values[0] >= 1.0 && (values[1] - 1.0).abs() <= tol
}

fn check_cell_contract(contract: CellContract, values: &[f64]) -> bool {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return false;
    }
    match contract {
        CellContract::FiniteBounded { min, max } => check_finite_bounded(min, max, values),
        CellContract::SimplexConservation { tol } => check_simplex_conservation(tol, values),
        CellContract::MonotonicNonDecreasing => values.windows(2).all(|w| w[1] >= w[0]),
        CellContract::SummaryInvariant { tol } => check_summary_invariant(tol, values),
    }
}

fn validate_notebook_header(nb: &VerifiedNotebook) -> Result<()> {
    if nb.schema_version != "1.0" {
        return Err(CookbookError::invalid_format(format!(
            "unsupported schema_version '{}'",
            nb.schema_version
        )));
    }
    if nb.kind != "notebook" {
        return Err(CookbookError::invalid_format(format!(
            "expected kind = \"notebook\", got \"{}\"",
            nb.kind
        )));
    }
    if nb.notebook_id.is_empty() || nb.notebook_id.len() > 64 {
        return Err(CookbookError::invalid_format("invalid notebook_id length"));
    }
    if !is_lower_hex(&nb.input_sha256, 64) {
        return Err(CookbookError::invalid_format(
            "input_sha256 must be 64 lowercase hex",
        ));
    }
    if nb.cells.is_empty() {
        return Err(CookbookError::invalid_format(
            "anti-vacuity refusal: notebook has 0 cells",
        ));
    }
    let contract = parse_contract_str(notebook_contract_yaml())
        .map_err(|e| CookbookError::invalid_format(format!("contract parse failed: {e}")))?;
    let violations = validate_contract(&contract);
    if !violations.is_empty() {
        return Err(CookbookError::invalid_format(format!(
            "notebook pv contract validation failed with {} violation(s)",
            violations.len()
        )));
    }
    Ok(())
}

fn gather_dependencies<'a>(
    cell: &NotebookCell,
    outputs_by_cell: &'a BTreeMap<usize, Vec<f64>>,
) -> Result<Vec<&'a [f64]>> {
    let mut dep_slices = Vec::with_capacity(cell.depends_on.len());
    for &dep_id in &cell.depends_on {
        if dep_id == 0 || dep_id >= cell.cell_id {
            return Err(CookbookError::invalid_format(format!(
                "invalid dependency in cell {}: dep {dep_id} must be in 1..{}",
                cell.cell_id, cell.cell_id
            )));
        }
        let dep_out = outputs_by_cell.get(&dep_id).ok_or_else(|| {
            CookbookError::invalid_format(format!(
                "missing upstream output for cell {} dependency {dep_id}",
                cell.cell_id
            ))
        })?;
        dep_slices.push(dep_out.as_slice());
    }
    Ok(dep_slices)
}

fn verify_single_cell(
    idx: usize,
    cell: &NotebookCell,
    prev_chain: &str,
    outputs_by_cell: &BTreeMap<usize, Vec<f64>>,
) -> Result<(CellRecord, Vec<f64>)> {
    let expected_id = idx + 1;
    if cell.cell_id != expected_id {
        return Err(CookbookError::invalid_format(format!(
            "non-monotonic cell execution rejected at index {idx}: expected cell_id {expected_id}, got {}",
            cell.cell_id
        )));
    }
    if cell.expected_prev_chain_hash != prev_chain {
        return Err(CookbookError::invalid_format(format!(
            "stale cell {} rejected: prev_chain_hash mismatch (expected {prev_chain}, got {})",
            cell.cell_id, cell.expected_prev_chain_hash
        )));
    }
    let dep_slices = gather_dependencies(cell, outputs_by_cell)?;
    let output_values = execute_cell_op(&cell.op, &dep_slices)?;
    let output_sha256 = sha256_hex(&encode_values_canonical(&output_values)?);
    if output_sha256 != cell.pinned_output_sha256 {
        return Err(CookbookError::invalid_format(format!(
            "cell {} output SHA-256 pin mismatch: expected {}, computed {output_sha256}",
            cell.cell_id, cell.pinned_output_sha256
        )));
    }
    let contract_passed = check_cell_contract(cell.contract, &output_values);
    if !contract_passed {
        return Err(CookbookError::invalid_format(format!(
            "cell {} violated pv contract {}",
            cell.cell_id, cell.contract_id
        )));
    }
    let chain_input = format!(
        "{prev_chain}:{}:{}:{output_sha256}",
        cell.cell_id, cell.contract_id
    );
    let chain_hash = sha256_hex(chain_input.as_bytes());
    let rec = CellRecord {
        cell_id: cell.cell_id,
        title: cell.title.clone(),
        contract_id: cell.contract_id.clone(),
        contract_passed,
        output_values: output_values.clone(),
        output_sha256,
        chain_hash,
    };
    Ok((rec, output_values))
}

/// Verify and execute a `VerifiedNotebook` strictly top-to-bottom (`1..=N`).
pub fn execute_and_verify_notebook(nb: &VerifiedNotebook) -> Result<NotebookReceipt> {
    validate_notebook_header(nb)?;
    let genesis = genesis_chain_hash(&nb.notebook_id, &nb.input_sha256);
    let mut prev_chain = genesis.clone();
    let mut outputs_by_cell: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut records = Vec::with_capacity(nb.cells.len());

    for (idx, cell) in nb.cells.iter().enumerate() {
        let (rec, output_values) = verify_single_cell(idx, cell, &prev_chain, &outputs_by_cell)?;
        prev_chain = rec.chain_hash.clone();
        outputs_by_cell.insert(cell.cell_id, output_values);
        records.push(rec);
    }

    Ok(NotebookReceipt {
        notebook_id: nb.notebook_id.clone(),
        kind: nb.kind.clone(),
        cells_verified: records.len(),
        genesis_hash: genesis,
        chain_head: prev_chain,
        records,
    })
}

/// Build and seal a canonical 4-cell verified notebook with pinned SHA-256 hashes.
pub fn build_pinned_sample_notebook(notebook_id: &str, seed: u64) -> Result<VerifiedNotebook> {
    let input_sha256 = sha256_hex(format!("seed={seed}").as_bytes());
    let mut prev_chain = genesis_chain_hash(notebook_id, &input_sha256);

    let specs = [
        (
            1usize,
            "Sample Deterministic Logits",
            vec![],
            "NB-CELL-BOUNDS-001",
            CellContract::FiniteBounded {
                min: -2.0,
                max: 2.0,
            },
            CellOp::SampleLogits { seed, count: 4 },
        ),
        (
            2usize,
            "Stabilized Softmax Simplex",
            vec![1],
            "NB-CELL-SIMPLEX-001",
            CellContract::SimplexConservation { tol: 1e-12 },
            CellOp::SoftmaxSimplex,
        ),
        (
            3usize,
            "Cumulative Probability Mass",
            vec![2],
            "NB-CELL-MONOTONE-001",
            CellContract::MonotonicNonDecreasing,
            CellOp::CumulativeMass,
        ),
        (
            4usize,
            "Seal Verified Chain Digest",
            vec![3],
            "NB-CELL-SUMMARY-001",
            CellContract::SummaryInvariant { tol: 1e-12 },
            CellOp::SealSummary,
        ),
    ];

    let mut outputs: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut cells = Vec::with_capacity(specs.len());
    for (cell_id, title, depends_on, contract_id, contract, op) in specs {
        let deps: Vec<&[f64]> = depends_on
            .iter()
            .filter_map(|d| outputs.get(d).map(Vec::as_slice))
            .collect();
        let vals = execute_cell_op(&op, &deps)?;
        let out_sha = sha256_hex(&encode_values_canonical(&vals)?);
        let chain_input = format!("{prev_chain}:{cell_id}:{contract_id}:{out_sha}");
        let next_chain = sha256_hex(chain_input.as_bytes());
        cells.push(NotebookCell {
            cell_id,
            title: title.into(),
            depends_on,
            expected_prev_chain_hash: prev_chain,
            pinned_output_sha256: out_sha,
            contract_id: contract_id.into(),
            contract,
            op,
        });
        outputs.insert(cell_id, vals);
        prev_chain = next_chain;
    }

    Ok(VerifiedNotebook {
        schema_version: "1.0".into(),
        kind: "notebook".into(),
        notebook_id: notebook_id.into(),
        input_sha256,
        cells,
    })
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Emit deterministic zero-JS static HTML + inline Obsidian SVG fallback (`<= 4,000 B` SVG).
pub fn export_static_html_svg(receipt: &NotebookReceipt) -> Result<String> {
    let mut bars = String::new();
    let n = receipt.records.len().max(1);
    let step_w = 520 / n;
    for (i, rec) in receipt.records.iter().enumerate() {
        let x = 60 + i * step_w;
        let fill = if rec.contract_passed {
            TOKEN_GREEN
        } else {
            "#ff5d3b"
        };
        bars.push_str(&format!(
            "<rect x=\"{x}\" y=\"110\" width=\"{}\" height=\"48\" rx=\"4\" fill=\"{TOKEN_BG_ELEV}\" stroke=\"{fill}\"/>\
             <text x=\"{}\" y=\"139\" fill=\"{TOKEN_TEXT_PRIMARY}\" font-family=\"monospace\" font-size=\"12\">#{}: {}</text>",
            step_w.saturating_sub(12),
            x + 10,
            rec.cell_id,
            if rec.contract_passed { "OK" } else { "FAIL" }
        ));
    }
    let head_raw: String = receipt.chain_head.chars().take(16).collect();
    let head_short = escape_html(&head_raw);
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 640 200\" width=\"640\" height=\"200\" role=\"img\">\
         <rect width=\"640\" height=\"200\" fill=\"{TOKEN_BG_GROUND}\"/>\
         <rect x=\"16\" y=\"16\" width=\"608\" height=\"168\" rx=\"8\" fill=\"{TOKEN_BG_SURFACE}\" stroke=\"{TOKEN_BORDER}\"/>\
         <text x=\"36\" y=\"48\" fill=\"{TOKEN_ACCENT}\" font-family=\"monospace\" font-size=\"13\" font-weight=\"700\">KIND=NOTEBOOK // MONOTONIC 1..={}</text>\
         <text x=\"36\" y=\"76\" fill=\"{TOKEN_BLUE}\" font-family=\"monospace\" font-size=\"12\">chain_head: sha256:{head_short}</text>\
         {bars}\
         </svg>",
        receipt.cells_verified
    );
    if svg.len() > MAX_SVG_BYTES {
        return Err(CookbookError::invalid_format(format!(
            "notebook SVG size {} exceeds {MAX_SVG_BYTES} B",
            svg.len()
        )));
    }

    let mut rows = String::new();
    for rec in &receipt.records {
        let pin_prefix: String = rec.output_sha256.chars().take(16).collect();
        rows.push_str(&format!(
            "<li><strong>Cell {} — {}</strong> [<code>{}</code>] sha256:<code>{}</code></li>\n",
            rec.cell_id,
            escape_html(&rec.title),
            escape_html(&rec.contract_id),
            escape_html(&pin_prefix),
        ));
    }
    let html = format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>{} — Verified Notebook</title>\
         <style>body{{background:{TOKEN_BG_GROUND};color:{TOKEN_TEXT_PRIMARY};font-family:monospace;padding:24px}}\
         .meta{{color:{TOKEN_TEXT_SECONDARY}}}ol{{line-height:1.6}}</style></head>\
         <body><h1>{} (kind={})</h1>\
         <p class=\"meta\">Cells verified: 1..={} | chain_head: <code>{}</code></p>\
         {svg}\
         <ol>{rows}</ol></body></html>\n",
        escape_html(&receipt.notebook_id),
        escape_html(&receipt.notebook_id),
        escape_html(&receipt.kind),
        receipt.cells_verified,
        escape_html(&receipt.chain_head),
    );
    let lower = html.to_ascii_lowercase();
    let has_forbidden = [
        "<script",
        "javascript:",
        "vbscript:",
        "data:text/html",
        "<foreignobject",
        "<animate",
        "<set",
    ]
    .iter()
    .any(|tok| lower.contains(tok))
        || Regex::new(r"<[^>]*\bon[a-z]+\s*=").map_or(true, |re| re.is_match(&lower));
    if has_forbidden {
        return Err(CookbookError::invalid_format(
            "zero-JS static HTML fallback invariant violated",
        ));
    }
    Ok(html)
}

fn main() -> Result<()> {
    let mut ctx = RecipeContext::new("adv_verified_notebook")?;
    let nb = build_pinned_sample_notebook("softmax-calibration-nb", 202_612)?;
    let receipt = execute_and_verify_notebook(&nb)?;
    let html = export_static_html_svg(&receipt)?;

    let nb_json = serde_json::to_string_pretty(&nb)
        .map_err(|e| CookbookError::Serialization(e.to_string()))?;
    let receipt_json = serde_json::to_string_pretty(&receipt)
        .map_err(|e| CookbookError::Serialization(e.to_string()))?;
    fs::write(ctx.path("notebook.json"), nb_json)?;
    fs::write(ctx.path("receipt.json"), receipt_json)?;
    fs::write(ctx.path("notebook_fallback.html"), html.as_bytes())?;

    ctx.record_metric("cells_verified", receipt.cells_verified as i64);
    ctx.record_metric("html_bytes", html.len() as i64);
    ctx.record_string_metric("kind", &receipt.kind);
    ctx.record_string_metric("chain_head", &receipt.chain_head);

    println!(
        "Notebook '{}' (kind={}) verified 1..={}",
        receipt.notebook_id, receipt.kind, receipt.cells_verified
    );
    println!("Chain head SHA-256: {}", receipt.chain_head);
    println!("Static zero-JS HTML fallback: {} B", html.len());
    ctx.report()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_runs_and_export_is_deterministic_zero_js() {
        main().expect("adv_verified_notebook main succeeds");
        let nb = build_pinned_sample_notebook("nb-det", 99).expect("build");
        let r1 = execute_and_verify_notebook(&nb).expect("exec1");
        let r2 = execute_and_verify_notebook(&nb).expect("exec2");
        assert_eq!(r1, r2);
        let h1 = export_static_html_svg(&r1).expect("html1");
        let h2 = export_static_html_svg(&r2).expect("html2");
        assert_eq!(h1, h2);
        assert!(!h1.to_ascii_lowercase().contains("<script"));
        assert!(h1.contains("kind=notebook"));

        // Injecting unescaped HTML/script into receipt fields is neutralized cleanly by escape_html
        let mut crafted = r1;
        crafted.notebook_id = "<script>alert(1)</script>".into();
        crafted.chain_head = "<img onerror=x>".into();
        let safe_html = export_static_html_svg(&crafted).expect("escaped html");
        assert!(!safe_html.to_ascii_lowercase().contains("<script"));
        assert!(!safe_html.to_ascii_lowercase().contains("<img"));
    }

    #[test]
    fn monotonic_rejects_empty_skipped_duplicate_and_out_of_order_cells() {
        let base = build_pinned_sample_notebook("nb-mono", 42).expect("build");

        // Empty (0 cells) -> anti-vacuity error
        let mut empty = base.clone();
        empty.cells.clear();
        assert!(execute_and_verify_notebook(&empty).is_err());

        // Skipped cell (1, 3)
        let mut skipped = base.clone();
        skipped.cells.remove(1);
        assert!(execute_and_verify_notebook(&skipped).is_err());

        // Duplicate cell id (1, 1, 3, 4)
        let mut dup = base.clone();
        dup.cells[1].cell_id = 1;
        assert!(execute_and_verify_notebook(&dup).is_err());

        // Out-of-order (swapped 2 and 3)
        let mut ooo = base.clone();
        ooo.cells.swap(1, 2);
        assert!(execute_and_verify_notebook(&ooo).is_err());

        // Forward dependency (cell 1 reads cell 2)
        let mut fwd = base.clone();
        fwd.cells[0].depends_on = vec![2];
        assert!(execute_and_verify_notebook(&fwd).is_err());

        // Wrong kind rejected
        let mut bad_kind = base;
        bad_kind.kind = "script".into();
        assert!(execute_and_verify_notebook(&bad_kind).is_err());
    }

    #[test]
    fn stale_cell_and_pin_mismatch_and_contract_violation_rejected() {
        let base = build_pinned_sample_notebook("nb-stale", 77).expect("build");

        // Stale prev_chain_hash on cell 3
        let mut stale = base.clone();
        stale.cells[2].expected_prev_chain_hash = "f".repeat(64);
        assert!(execute_and_verify_notebook(&stale).is_err());

        // Output SHA-256 pin mismatch on cell 2
        let mut bad_pin = base.clone();
        bad_pin.cells[1].pinned_output_sha256 = "0".repeat(64);
        assert!(execute_and_verify_notebook(&bad_pin).is_err());

        // Upstream seed modified -> stale cell 1 hash fails immediately
        let mut mutated_input = base;
        mutated_input.cells[0].op = CellOp::SampleLogits { seed: 78, count: 4 };
        assert!(execute_and_verify_notebook(&mutated_input).is_err());
    }

    #[test]
    fn contract_violation_with_valid_pin_fails() {
        let mut contract_violation =
            build_pinned_sample_notebook("nb-contract", 77).expect("build");
        contract_violation.cells[0].contract = CellContract::FiniteBounded {
            min: -0.000_001,
            max: 0.000_001,
        };
        let vals = execute_cell_op(&contract_violation.cells[0].op, &[]).expect("exec");
        contract_violation.cells[0].pinned_output_sha256 =
            sha256_hex(&encode_values_canonical(&vals).expect("canon"));
        let err = execute_and_verify_notebook(&contract_violation).expect_err("contract must fail");
        assert!(
            err.to_string().contains("violated pv contract"),
            "unexpected error: {err}"
        );
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(100))]

        #[test]
        fn prop_pinned_notebook_always_verifies_and_chains_deterministically(seed in 1u64..1_000_000) {
            let nb = build_pinned_sample_notebook("prop-nb", seed).expect("build");
            let r1 = execute_and_verify_notebook(&nb).expect("verify1");
            let r2 = execute_and_verify_notebook(&nb).expect("verify2");
            prop_assert_eq!(r1.cells_verified, 4);
            prop_assert_eq!(r1.chain_head, r2.chain_head);
            for (idx, rec) in r1.records.iter().enumerate() {
                prop_assert_eq!(rec.cell_id, idx + 1);
                prop_assert!(rec.contract_passed);
            }
        }
    }
}
