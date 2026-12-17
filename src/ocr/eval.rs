//! Falsifiable OCR evaluation metrics (CER, WER, hard code-punctuation error rate)
//! and machine-readable evaluation receipts with Andon-cord publish gating.

use crate::ocr::ctc::ctc_greedy_decode;
use crate::ocr::model::RecBase;
use crate::ocr::synth::LineImage;
use crate::ocr::Vocab;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Key code digraphs and confusable tokens tracked individually in `EvalReceipt`.
pub const TRACKED_CODE_TOKENS: &[&str] = &["->", "=>", "::", "()", "+=", "&mut", "`", "0x"];

/// Exact occurrence recovery rate for a single tracked code token/digraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenRecovery {
    pub token: String,
    pub ref_count: usize,
    pub base_matched: usize,
    pub finetuned_matched: usize,
}

/// Compute exact occurrence recovery counts for each tracked token across a split.
#[must_use]
pub fn compute_token_recovery(
    samples: &[(LineImage, String)],
    base_preds: &[String],
    ft_preds: &[String],
) -> Vec<TokenRecovery> {
    TRACKED_CODE_TOKENS
        .iter()
        .filter_map(|&tok| {
            let mut ref_count = 0usize;
            let mut base_matched = 0usize;
            let mut finetuned_matched = 0usize;
            for (((_, gt), bp), fp) in samples.iter().zip(base_preds.iter()).zip(ft_preds.iter()) {
                let rc = gt.matches(tok).count();
                if rc > 0 {
                    ref_count += rc;
                    base_matched += bp.matches(tok).count().min(rc);
                    finetuned_matched += fp.matches(tok).count().min(rc);
                }
            }
            (ref_count > 0).then(|| TokenRecovery {
                token: tok.to_string(),
                ref_count,
                base_matched,
                finetuned_matched,
            })
        })
        .collect()
}
/// Code-critical ASCII characters frequently confused by generic prose OCR (including backticks & quotes).
pub const HARD_CODE_CHARS: &[char] = &[
    '0', 'O', '1', 'l', 'I', '-', '>', '=', ':', '<', '(', ')', '[', ']', '{', '}', '&', '\'', '"',
    '`', '_', '/', '\\', '|', '*', '+', '~', '^', ';', '#',
];

/// Aggregate metrics over an evaluation split.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitMetrics {
    /// Number of evaluated line images.
    pub num_lines: usize,
    /// Character Error Rate (`edit_distance / ref_chars`).
    pub cer: f64,
    /// Word Error Rate (`word_edit_distance / ref_words`).
    pub wer: f64,
    /// Fraction of lines matching ground truth with zero character errors.
    pub exact_match_rate: f64,
    /// Error rate restricted to `HARD_CODE_CHARS` (edit distance on filtered strings).
    pub hard_punct_cer: f64,
    /// Mean greedy CTC confidence across frames.
    pub mean_confidence: f64,
}

/// Before/after evaluation receipt enforcing the Popperian publish gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReceipt {
    pub schema: String,
    pub model_name: String,
    pub upstream_source: String,
    pub base_code_metrics: SplitMetrics,
    pub finetuned_code_metrics: SplitMetrics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finetuned_int8_code_metrics: Option<SplitMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finetuned_int8_unseen_metrics: Option<SplitMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finetuned_int8_latin_metrics: Option<SplitMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_font_base_metrics: Option<SplitMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_font_ft_metrics: Option<SplitMetrics>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seen_fonts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unseen_fonts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub latin_fonts: Vec<String>,
    pub base_latin_metrics: SplitMetrics,
    pub finetuned_latin_metrics: SplitMetrics,
    pub code_cer_delta: f64,
    pub hard_punct_cer_delta: f64,
    pub latin_cer_regression: f64,
    pub max_allowed_latin_regression: f64,
    pub gate_passed: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub artifact_blake3: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_recovery: Vec<TokenRecovery>,
    pub sample_comparisons: Vec<SampleComparison>,
}

/// Side-by-side prediction comparison for human inspection in receipts and model cards.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleComparison {
    pub ground_truth: String,
    pub base_pred: String,
    pub finetuned_pred: String,
    pub base_cer: f64,
    pub finetuned_cer: f64,
}

/// Compute Levenshtein edit distance between two slices.
#[must_use]
pub fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Character error rate between reference and hypothesis strings.
#[must_use]
pub fn line_cer(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    levenshtein(&r, &h) as f64 / r.len() as f64
}

fn filter_hard_chars(s: &str) -> Vec<char> {
    s.chars().filter(|c| HARD_CODE_CHARS.contains(c)).collect()
}

struct LineEvalRow {
    pred: String,
    conf: f32,
    c_err: usize,
    c_ref: usize,
    w_err: usize,
    w_ref: usize,
    h_err: usize,
    h_ref: usize,
    exact: bool,
}

/// Evaluate `model` in parallel on `(LineImage, ground_truth)` pairs.
#[must_use]
pub fn evaluate_split(
    model: &RecBase,
    samples: &[(LineImage, String)],
    vocab: &Vocab,
) -> (SplitMetrics, Vec<String>) {
    let results: Vec<LineEvalRow> = samples
        .par_iter()
        .map(|(img, gt)| {
            let (input, w, w_pad) = img.to_model_input(true);
            let out = model.forward(&input, w, w_pad);
            let (pred, conf) = ctc_greedy_decode(&out.logits, out.t_len, out.ncls, vocab);

            let rc: Vec<char> = gt.chars().collect();
            let hc: Vec<char> = pred.chars().collect();
            let c_err = levenshtein(&rc, &hc);

            let rw: Vec<&str> = gt.split_whitespace().collect();
            let hw: Vec<&str> = pred.split_whitespace().collect();
            let w_err = levenshtein(&rw, &hw);

            let rh = filter_hard_chars(gt);
            let hh = filter_hard_chars(&pred);
            let h_err = levenshtein(&rh, &hh);

            let exact = pred == *gt;
            LineEvalRow {
                pred,
                conf,
                c_err,
                c_ref: rc.len(),
                w_err,
                w_ref: rw.len(),
                h_err,
                h_ref: rh.len(),
                exact,
            }
        })
        .collect();

    let mut preds = Vec::with_capacity(results.len());
    let mut tot_c_err = 0usize;
    let mut tot_c_ref = 0usize;
    let mut tot_w_err = 0usize;
    let mut tot_w_ref = 0usize;
    let mut tot_h_err = 0usize;
    let mut tot_h_ref = 0usize;
    let mut exact_cnt = 0usize;
    let mut conf_sum = 0.0_f64;

    for row in results {
        preds.push(row.pred);
        conf_sum += f64::from(row.conf);
        tot_c_err += row.c_err;
        tot_c_ref += row.c_ref;
        tot_w_err += row.w_err;
        tot_w_ref += row.w_ref;
        tot_h_err += row.h_err;
        tot_h_ref += row.h_ref;
        if row.exact {
            exact_cnt += 1;
        }
    }

    let n = samples.len().max(1);
    let metrics = SplitMetrics {
        num_lines: samples.len(),
        cer: tot_c_err as f64 / tot_c_ref.max(1) as f64,
        wer: tot_w_err as f64 / tot_w_ref.max(1) as f64,
        exact_match_rate: exact_cnt as f64 / n as f64,
        hard_punct_cer: tot_h_err as f64 / tot_h_ref.max(1) as f64,
        mean_confidence: conf_sum / n as f64,
    };
    (metrics, preds)
}

/// Build an `EvalReceipt` checking the falsifiable publish gate:
/// - `finetuned_code_metrics.cer < base_code_metrics.cer`
/// - `latin_cer_regression <= max_allowed_latin_regression` (default `0.02`)
#[must_use]
pub fn build_receipt(
    model_name: &str,
    upstream_source: &str,
    base_code: SplitMetrics,
    ft_code: SplitMetrics,
    base_latin: SplitMetrics,
    ft_latin: SplitMetrics,
    max_allowed_latin_regression: f64,
    code_samples: &[(LineImage, String)],
    base_code_preds: &[String],
    ft_code_preds: &[String],
) -> EvalReceipt {
    let code_cer_delta = ft_code.cer - base_code.cer;
    let hard_punct_cer_delta = ft_code.hard_punct_cer - base_code.hard_punct_cer;
    let latin_cer_regression = (ft_latin.cer - base_latin.cer).max(0.0);
    let gate_passed =
        ft_code.cer < base_code.cer && latin_cer_regression <= max_allowed_latin_regression;

    let sample_comparisons = code_samples
        .iter()
        .zip(base_code_preds.iter())
        .zip(ft_code_preds.iter())
        .take(12)
        .map(|(((_, gt), bp), fp)| SampleComparison {
            ground_truth: gt.clone(),
            base_pred: bp.clone(),
            finetuned_pred: fp.clone(),
            base_cer: line_cer(gt, bp),
            finetuned_cer: line_cer(gt, fp),
        })
        .collect();

    let token_recovery = compute_token_recovery(code_samples, base_code_preds, ft_code_preds);

    EvalReceipt {
        schema: "apr-ocr-eval-receipt/v1".to_string(),
        model_name: model_name.to_string(),
        upstream_source: upstream_source.to_string(),
        base_code_metrics: base_code,
        finetuned_code_metrics: ft_code,
        finetuned_int8_code_metrics: None,
        finetuned_int8_unseen_metrics: None,
        finetuned_int8_latin_metrics: None,
        unseen_font_base_metrics: None,
        unseen_font_ft_metrics: None,
        seen_fonts: Vec::new(),
        unseen_fonts: Vec::new(),
        latin_fonts: Vec::new(),
        base_latin_metrics: base_latin,
        finetuned_latin_metrics: ft_latin,
        code_cer_delta,
        hard_punct_cer_delta,
        latin_cer_regression,
        max_allowed_latin_regression,
        gate_passed,
        artifact_blake3: BTreeMap::new(),
        token_recovery,
        sample_comparisons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_control_zero_improvement_fails_gate() {
        let m = SplitMetrics {
            num_lines: 10,
            cer: 0.05,
            wer: 0.2,
            exact_match_rate: 0.5,
            hard_punct_cer: 0.1,
            mean_confidence: 0.9,
        };
        let r = build_receipt(
            "m",
            "s",
            m.clone(),
            m.clone(),
            m.clone(),
            m,
            0.02,
            &[],
            &[],
            &[],
        );
        assert!(!r.gate_passed, "identical CER must NOT pass publish gate");
    }

    #[test]
    fn negative_control_latin_regression_trips_andon_cord() {
        let base_c = SplitMetrics {
            num_lines: 10,
            cer: 0.05,
            wer: 0.2,
            exact_match_rate: 0.5,
            hard_punct_cer: 0.1,
            mean_confidence: 0.9,
        };
        let ft_c = SplitMetrics {
            cer: 0.01,
            ..base_c.clone()
        };
        let base_l = SplitMetrics {
            cer: 0.01,
            ..base_c.clone()
        };
        let ft_l = SplitMetrics {
            cer: 0.05, // +4% regression > 2% cap
            ..base_c.clone()
        };
        let r = build_receipt("m", "s", base_c, ft_c, base_l, ft_l, 0.02, &[], &[], &[]);
        assert!(!r.gate_passed, "latin regression > 2% must fail gate");
    }

    #[test]
    fn levenshtein_and_cer_are_exact() {
        assert_eq!(levenshtein(b"fn main()", b"fn main()"), 0);
        assert_eq!(levenshtein(b"->", b"\xe2"), 2);
        let cer = line_cer("fn main() -> Result<()>", "fn main() → Result<)>");
        assert!(cer > 0.08 && cer < 0.25, "unexpected cer={cer}");
    }
}
