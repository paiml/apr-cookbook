//! Greedy CTC decoding and numerically stable log-space CTC loss + backward pass.
//!
//! Conventions match `PleIAs/Pleias-OCR` (`pleias_ocr/rec.py`):
//! - Class `0` is the CTC blank symbol.
//! - Class `1` is the empty/unknown symbol.
//! - Class `2 + i` maps to `vocab.chars()[i]`.

use crate::ocr::Vocab;

const NEG_INF: f32 = -1.0e30;

/// Decode a `[t_len, ncls]` logit matrix using greedy CTC decoding.
///
/// Returns `(decoded_text, mean_max_probability_confidence)`.
#[must_use]
pub fn ctc_greedy_decode(
    logits: &[f32],
    t_len: usize,
    ncls: usize,
    vocab: &Vocab,
) -> (String, f32) {
    if t_len == 0 || ncls == 0 || t_len.checked_mul(ncls).map_or(true, |n| logits.len() < n) {
        return (String::new(), 0.0);
    }

    let mut out = String::new();
    let mut prev: usize = 0;
    let mut conf_sum = 0.0_f64;

    for t in 0..t_len {
        let row = &logits[t * ncls..(t + 1) * ncls];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = c;
            }
        }
        let mut sum_exp = 0.0_f64;
        for &v in row {
            sum_exp += f64::from(v - best_val).exp();
        }
        let prob = if sum_exp.is_finite() && sum_exp > 0.0 {
            (1.0 / sum_exp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        conf_sum += prob;

        if best_id != prev && best_id > 1 {
            if let Some(tok) = vocab.token(best_id) {
                out.push_str(tok);
            }
        }
        prev = best_id;
    }

    let mean_conf = (conf_sum / t_len as f64) as f32;
    (out.trim().to_string(), mean_conf)
}

#[inline]
fn log_add_exp(a: f32, b: f32) -> f32 {
    if a <= NEG_INF * 0.5 {
        return b;
    }
    if b <= NEG_INF * 0.5 {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn ctc_min_frames(targets: &[usize]) -> usize {
    let mut min_frames = targets.len();
    for i in 1..targets.len() {
        if targets[i] == targets[i - 1] {
            min_frames += 1;
        }
    }
    min_frames
}

fn compute_log_softmax(logits: &[f32], t_len: usize, ncls: usize) -> Vec<f32> {
    let mut log_probs = vec![0.0_f32; t_len * ncls];
    for t in 0..t_len {
        let row = &logits[t * ncls..(t + 1) * ncls];
        let out_row = &mut log_probs[t * ncls..(t + 1) * ncls];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f64 = row.iter().map(|&v| f64::from(v - max_v).exp()).sum();
        let lse = max_v + (sum_e.ln() as f32);
        for (o, &v) in out_row.iter_mut().zip(row.iter()) {
            *o = v - lse;
        }
    }
    log_probs
}

fn ctc_forward_alpha(log_probs: &[f32], ext: &[usize], t_len: usize, ncls: usize) -> Vec<f32> {
    let s_len = ext.len();
    let mut alpha = vec![NEG_INF; t_len * s_len];
    alpha[0] = log_probs[ext[0]];
    if s_len > 1 {
        alpha[1] = log_probs[ext[1]];
    }
    for t in 1..t_len {
        let lp = &log_probs[t * ncls..(t + 1) * ncls];
        let prev = (t - 1) * s_len;
        let curr = t * s_len;
        for s in 0..s_len {
            let mut acc = alpha[prev + s];
            if s >= 1 {
                acc = log_add_exp(acc, alpha[prev + s - 1]);
            }
            if s >= 2 && ext[s] != 0 && ext[s] != ext[s - 2] {
                acc = log_add_exp(acc, alpha[prev + s - 2]);
            }
            alpha[curr + s] = acc + lp[ext[s]];
        }
    }
    alpha
}

fn ctc_backward_beta(log_probs: &[f32], ext: &[usize], t_len: usize, ncls: usize) -> Vec<f32> {
    let s_len = ext.len();
    let mut beta = vec![NEG_INF; t_len * s_len];
    let last = (t_len - 1) * s_len;
    beta[last + s_len - 1] = 0.0;
    if s_len > 1 {
        beta[last + s_len - 2] = 0.0;
    }
    for t in (0..t_len - 1).rev() {
        let lp_next = &log_probs[(t + 1) * ncls..(t + 2) * ncls];
        let curr = t * s_len;
        let next = (t + 1) * s_len;
        for s in 0..s_len {
            let mut acc = beta[next + s] + lp_next[ext[s]];
            if s + 1 < s_len {
                acc = log_add_exp(acc, beta[next + s + 1] + lp_next[ext[s + 1]]);
            }
            if s + 2 < s_len && ext[s] != 0 && ext[s + 2] != ext[s] {
                acc = log_add_exp(acc, beta[next + s + 2] + lp_next[ext[s + 2]]);
            }
            beta[curr + s] = acc;
        }
    }
    beta
}

fn ctc_logit_grads(
    log_probs: &[f32],
    alpha: &[f32],
    beta: &[f32],
    ext: &[usize],
    t_len: usize,
    ncls: usize,
    log_z: f32,
    inv_len: f32,
) -> Vec<f32> {
    let s_len = ext.len();
    let mut grad = vec![0.0_f32; t_len * ncls];
    let mut label_prob = vec![0.0_f32; ncls];
    for t in 0..t_len {
        let lp = &log_probs[t * ncls..(t + 1) * ncls];
        let g_row = &mut grad[t * ncls..(t + 1) * ncls];
        for &lbl in ext {
            label_prob[lbl] = 0.0;
        }
        for s in 0..s_len {
            let ab = alpha[t * s_len + s] + beta[t * s_len + s] - log_z;
            if ab > -80.0 {
                label_prob[ext[s]] += ab.exp();
            }
        }
        for c in 0..ncls {
            g_row[c] = (lp[c].exp() - label_prob[c]) * inv_len;
        }
    }
    grad
}

/// Compute mean-normalized CTC negative log-likelihood loss and exact gradient
/// `d(loss)/d(logits)` for a single sequence.
///
/// - `logits`: row-major `[t_len, ncls]`
/// - `targets`: non-blank target class IDs (`>= 1`)
///
/// Returns `(loss, grad_logits)` where `grad_logits` has length `t_len * ncls`.
/// If `t_len` is too short to emit `targets`, returns `(0.0, zeros)` safely.
#[must_use]
pub fn ctc_loss_and_grad(
    logits: &[f32],
    t_len: usize,
    ncls: usize,
    targets: &[usize],
) -> (f32, Vec<f32>) {
    if t_len == 0
        || ncls == 0
        || targets.is_empty()
        || t_len < ctc_min_frames(targets)
        || targets.iter().any(|&y| y == 0 || y >= ncls)
        || t_len.checked_mul(ncls).map_or(true, |n| logits.len() < n)
    {
        return (0.0, vec![0.0_f32; t_len.saturating_mul(ncls)]);
    }

    let s_len = 2 * targets.len() + 1;
    let mut ext = vec![0usize; s_len];
    for (i, &y) in targets.iter().enumerate() {
        ext[2 * i + 1] = y;
    }

    let log_probs = compute_log_softmax(logits, t_len, ncls);
    let alpha = ctc_forward_alpha(&log_probs, &ext, t_len, ncls);

    let last = (t_len - 1) * s_len;
    let log_z = if s_len > 1 {
        log_add_exp(alpha[last + s_len - 1], alpha[last + s_len - 2])
    } else {
        alpha[last]
    };
    if !log_z.is_finite() || log_z <= NEG_INF * 0.5 {
        return (0.0, vec![0.0_f32; t_len * ncls]);
    }

    let beta = ctc_backward_beta(&log_probs, &ext, t_len, ncls);
    let inv_len = 1.0 / (targets.len() as f32);
    let loss = -log_z * inv_len;
    let grad = ctc_logit_grads(&log_probs, &alpha, &beta, &ext, t_len, ncls, log_z, inv_len);
    (loss, grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_decode_collapses_repeats_and_blanks() {
        let vocab = Vocab::default_ascii();
        let ncls = vocab.num_classes();
        let id_f = vocab.encode("f")[0];
        let id_n = vocab.encode("n")[0];
        // Sequence: [f, f, blank, f, n, n] -> "ffn"
        let seq = [id_f, id_f, 0, id_f, id_n, id_n];
        let mut logits = vec![-5.0_f32; seq.len() * ncls];
        for (t, &c) in seq.iter().enumerate() {
            logits[t * ncls + c] = 5.0;
        }
        let (text, conf) = ctc_greedy_decode(&logits, seq.len(), ncls, &vocab);
        assert_eq!(text, "ffn");
        assert!(conf > 0.99);
    }

    #[test]
    fn ctc_gradient_matches_finite_differences() {
        let t_len = 6;
        let ncls = 5;
        let targets = [2usize, 2, 3]; // includes repeated label to exercise blank-skip logic
        let mut logits = vec![0.0_f32; t_len * ncls];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 0.8;
        }

        let (loss, grad) = ctc_loss_and_grad(&logits, t_len, ncls, &targets);
        assert!(loss > 0.0 && loss.is_finite());

        let eps = 1e-3_f32;
        let mut max_err = 0.0_f32;
        for i in 0..logits.len() {
            let mut lp = logits.clone();
            lp[i] += eps;
            let (l_plus, _) = ctc_loss_and_grad(&lp, t_len, ncls, &targets);

            let mut lm = logits.clone();
            lm[i] -= eps;
            let (l_minus, _) = ctc_loss_and_grad(&lm, t_len, ncls, &targets);

            let num_grad = (l_plus - l_minus) / (2.0 * eps);
            let err = (grad[i] - num_grad).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 2e-3,
            "CTC backward gradient mismatch: max_err={max_err}"
        );
    }
}
