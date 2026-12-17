//! Pure-Rust frozen-stem + top-block/head CTC fine-tuning engine for `RecBase`.
//!
//! Precomputes frozen prefix features (`stem -> proj -> blocks[0..freeze_blocks]`)
//! once in parallel via `rayon`, then optimizes `blocks[freeze_blocks..] + norm + head`
//! with AdamW, cosine LR decay, gradient clipping, and L2 anchor regularization
//! toward the base weights (preventing catastrophic forgetting on general Latin text).

use crate::ocr::model::{Conv1dBlock, Conv1dBlockGrad, RecBase, TailGrads};
use crate::ocr::synth::LineImage;
use crate::ocr::Vocab;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Hyperparameters for `RecBase` tail fine-tuning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneConfig {
    /// Number of leading `Conv1dBlock`s to keep frozen (`8` freezes blocks 0..8, trains blocks 8..10 + norm + head).
    pub freeze_blocks: usize,
    /// Number of training epochs over the cached dataset.
    pub epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Peak AdamW learning rate.
    pub learning_rate: f32,
    /// Minimum learning rate at end of cosine schedule.
    pub min_lr: f32,
    /// L2 anchor regularization pulling trainable weights toward base `rec_base` weights.
    pub anchor_lambda: f32,
    /// Global gradient norm clip threshold.
    pub max_grad_norm: f32,
    /// Deterministic RNG seed for mini-batch shuffling.
    pub seed: u64,
}

impl Default for FinetuneConfig {
    fn default() -> Self {
        Self {
            freeze_blocks: 8,
            epochs: 6,
            batch_size: 16,
            learning_rate: 3e-4,
            min_lr: 3e-5,
            anchor_lambda: 1e-3,
            max_grad_norm: 5.0,
            seed: 42,
        }
    }
}

/// Summary metrics returned after a fine-tuning run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneReport {
    /// Initial mean CTC loss on the first mini-batch.
    pub loss_initial: f32,
    /// Final mean CTC loss on the last epoch.
    pub loss_final: f32,
    /// Mean CTC loss per epoch.
    pub epoch_losses: Vec<f32>,
    /// Per-step mini-batch CTC loss history.
    #[serde(default)]
    pub step_losses: Vec<f32>,
    /// Total optimizer steps executed.
    pub total_steps: usize,
    /// Number of cached training samples.
    pub num_samples: usize,
}

impl FinetuneReport {
    /// True if final loss strictly improved over initial loss.
    #[must_use]
    pub fn loss_decreased(&self) -> bool {
        self.loss_final < self.loss_initial
    }
}

/// Precomputed frozen-stem training sample.
pub struct CachedSample {
    pub prefix_feat: Vec<f32>,
    pub t_len: usize,
    pub t_pad: usize,
    pub targets: Vec<usize>,
}

/// Precompute frozen prefix features for a slice of `(LineImage, ground_truth_text)` pairs in parallel.
#[must_use]
pub fn cache_prefix_features(
    model: &RecBase,
    samples: &[(LineImage, String)],
    vocab: &Vocab,
    freeze_blocks: usize,
) -> Vec<CachedSample> {
    samples
        .par_iter()
        .filter_map(|(img, text)| {
            let targets = vocab.encode(text);
            if targets.is_empty() {
                return None;
            }
            let (input, w, w_pad) = img.to_model_input(true);
            let (prefix_feat, t_len, t_pad) = model.forward_prefix(&input, w, w_pad, freeze_blocks);
            // Skip samples whose frame length cannot fit the CTC target.
            let mut min_frames = targets.len();
            for i in 1..targets.len() {
                if targets[i] == targets[i - 1] {
                    min_frames += 1;
                }
            }
            if t_len < min_frames {
                return None;
            }
            Some(CachedSample {
                prefix_feat,
                t_len,
                t_pad,
                targets,
            })
        })
        .collect()
}

struct AdamTensor {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamTensor {
    fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(
        &mut self,
        param: &mut [f32],
        base: &[f32],
        grad: &[f32],
        lr: f32,
        anchor_lambda: f32,
        bc1: f32,
        bc2: f32,
    ) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        for i in 0..param.len() {
            let g = grad[i] + anchor_lambda * (param[i] - base[i]);
            self.m[i] = BETA1 * self.m[i] + (1.0 - BETA1) * g;
            self.v[i] = BETA2 * self.v[i] + (1.0 - BETA2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            param[i] -= lr * m_hat / (v_hat.sqrt() + EPS);
        }
    }
}

struct BlockAdamState {
    dw_w: AdamTensor,
    dw_b: AdamTensor,
    bn_w: AdamTensor,
    bn_b: AdamTensor,
    up_w: AdamTensor,
    up_b: AdamTensor,
    se0_w: AdamTensor,
    se0_b: AdamTensor,
    se2_w: AdamTensor,
    se2_b: AdamTensor,
    down_w: AdamTensor,
    down_b: AdamTensor,
}

impl BlockAdamState {
    fn new(blk: &Conv1dBlock) -> Self {
        Self {
            dw_w: AdamTensor::zeros(blk.dw_w.len()),
            dw_b: AdamTensor::zeros(blk.dw_b.len()),
            bn_w: AdamTensor::zeros(blk.bn.weight.len()),
            bn_b: AdamTensor::zeros(blk.bn.bias.len()),
            up_w: AdamTensor::zeros(blk.up_w.len()),
            up_b: AdamTensor::zeros(blk.up_b.len()),
            se0_w: AdamTensor::zeros(blk.se0_w.len()),
            se0_b: AdamTensor::zeros(blk.se0_b.len()),
            se2_w: AdamTensor::zeros(blk.se2_w.len()),
            se2_b: AdamTensor::zeros(blk.se2_b.len()),
            down_w: AdamTensor::zeros(blk.down_w.len()),
            down_b: AdamTensor::zeros(blk.down_b.len()),
        }
    }

    fn step(
        &mut self,
        blk: &mut Conv1dBlock,
        base: &Conv1dBlock,
        g: &Conv1dBlockGrad,
        lr: f32,
        anchor: f32,
        bc1: f32,
        bc2: f32,
    ) {
        self.dw_w
            .step(&mut blk.dw_w, &base.dw_w, &g.dw_w, lr, anchor, bc1, bc2);
        self.dw_b
            .step(&mut blk.dw_b, &base.dw_b, &g.dw_b, lr, anchor, bc1, bc2);
        self.bn_w.step(
            &mut blk.bn.weight,
            &base.bn.weight,
            &g.bn_w,
            lr,
            anchor,
            bc1,
            bc2,
        );
        self.bn_b.step(
            &mut blk.bn.bias,
            &base.bn.bias,
            &g.bn_b,
            lr,
            anchor,
            bc1,
            bc2,
        );
        self.up_w
            .step(&mut blk.up_w, &base.up_w, &g.up_w, lr, anchor, bc1, bc2);
        self.up_b
            .step(&mut blk.up_b, &base.up_b, &g.up_b, lr, anchor, bc1, bc2);
        self.se0_w
            .step(&mut blk.se0_w, &base.se0_w, &g.se0_w, lr, anchor, bc1, bc2);
        self.se0_b
            .step(&mut blk.se0_b, &base.se0_b, &g.se0_b, lr, anchor, bc1, bc2);
        self.se2_w
            .step(&mut blk.se2_w, &base.se2_w, &g.se2_w, lr, anchor, bc1, bc2);
        self.se2_b
            .step(&mut blk.se2_b, &base.se2_b, &g.se2_b, lr, anchor, bc1, bc2);
        self.down_w.step(
            &mut blk.down_w,
            &base.down_w,
            &g.down_w,
            lr,
            anchor,
            bc1,
            bc2,
        );
        self.down_b.step(
            &mut blk.down_b,
            &base.down_b,
            &g.down_b,
            lr,
            anchor,
            bc1,
            bc2,
        );
    }
}

fn cosine_lr(cfg: &FinetuneConfig, step_idx: usize, total_steps: usize) -> f32 {
    let progress = if total_steps <= 1 {
        0.0
    } else {
        ((step_idx - 1) as f32 / (total_steps - 1) as f32).clamp(0.0, 1.0)
    };
    let cos_decay = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * cos_decay
}

fn clip_or_skip_grads(grads: &mut TailGrads, max_grad_norm: f32) -> bool {
    let gnorm = grads.l2_norm();
    if !gnorm.is_finite() {
        return false;
    }
    if gnorm > max_grad_norm {
        grads.scale(max_grad_norm / gnorm);
    }
    true
}

/// Fine-tune `model` in place on `cached` samples using frozen-stem + top-block/head anchor-regularized CTC Adam.
pub fn finetune_tail(
    model: &mut RecBase,
    cached: &[CachedSample],
    cfg: &FinetuneConfig,
) -> FinetuneReport {
    let freeze = cfg.freeze_blocks.min(model.blocks.len());
    if cached.is_empty() || cfg.epochs == 0 {
        return FinetuneReport {
            loss_initial: 0.0,
            loss_final: 0.0,
            epoch_losses: Vec::new(),
            step_losses: Vec::new(),
            total_steps: 0,
            num_samples: cached.len(),
        };
    }

    let base_snapshot = model.clone();
    let mut block_states: Vec<BlockAdamState> = model.blocks[freeze..]
        .iter()
        .map(BlockAdamState::new)
        .collect();
    let mut norm_w_state = AdamTensor::zeros(model.norm_w.len());
    let mut norm_b_state = AdamTensor::zeros(model.norm_b.len());
    let mut head_w_state = AdamTensor::zeros(model.head_w.len());
    let mut head_b_state = AdamTensor::zeros(model.head_b.len());

    let batch_size = cfg.batch_size.max(1);
    let steps_per_epoch = cached.len().div_ceil(batch_size);
    let total_planned_steps = (steps_per_epoch * cfg.epochs).max(1);

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut indices: Vec<usize> = (0..cached.len()).collect();
    let mut step_idx = 0usize;
    let mut loss_initial: Option<f32> = None;
    let mut epoch_losses = Vec::with_capacity(cfg.epochs);
    let mut step_losses = Vec::with_capacity(total_planned_steps);

    for _epoch in 0..cfg.epochs {
        for i in (1..indices.len()).rev() {
            let j = rng.gen_range(0..=i);
            indices.swap(i, j);
        }

        let mut epoch_loss_sum = 0.0_f64;
        let mut epoch_count = 0usize;

        for chunk in indices.chunks(batch_size) {
            let (batch_loss_sum, mut batch_grads) = chunk
                .par_iter()
                .map(|&idx| {
                    let s = &cached[idx];
                    let (loss, g) = model.forward_tail_and_backward(
                        &s.prefix_feat,
                        s.t_len,
                        s.t_pad,
                        freeze,
                        &s.targets,
                    );
                    (f64::from(loss), g)
                })
                .reduce(
                    || (0.0_f64, TailGrads::zeros_like(model, freeze)),
                    |(l1, mut g1), (l2, g2)| {
                        g1.add_assign(&g2);
                        (l1 + l2, g1)
                    },
                );

            let inv_bs = 1.0 / (chunk.len() as f32);
            batch_grads.scale(inv_bs);
            let mean_batch_loss = (batch_loss_sum / chunk.len() as f64) as f32;
            if loss_initial.is_none() {
                loss_initial = Some(mean_batch_loss);
            }
            step_losses.push(mean_batch_loss);
            epoch_loss_sum += batch_loss_sum;
            epoch_count += chunk.len();

            if !clip_or_skip_grads(&mut batch_grads, cfg.max_grad_norm) {
                continue;
            }

            // Cosine learning rate schedule (step 1 starts at peak learning_rate).
            step_idx += 1;
            let lr = cosine_lr(cfg, step_idx, total_planned_steps);
            let bc1 = 1.0 - 0.9_f32.powi(step_idx as i32);
            let bc2 = 1.0 - 0.999_f32.powi(step_idx as i32);

            for (i, state) in block_states.iter_mut().enumerate() {
                state.step(
                    &mut model.blocks[freeze + i],
                    &base_snapshot.blocks[freeze + i],
                    &batch_grads.blocks[i],
                    lr,
                    cfg.anchor_lambda,
                    bc1,
                    bc2,
                );
            }
            norm_w_state.step(
                &mut model.norm_w,
                &base_snapshot.norm_w,
                &batch_grads.norm_w,
                lr,
                cfg.anchor_lambda,
                bc1,
                bc2,
            );
            norm_b_state.step(
                &mut model.norm_b,
                &base_snapshot.norm_b,
                &batch_grads.norm_b,
                lr,
                cfg.anchor_lambda,
                bc1,
                bc2,
            );
            head_w_state.step(
                &mut model.head_w,
                &base_snapshot.head_w,
                &batch_grads.head_w,
                lr,
                cfg.anchor_lambda,
                bc1,
                bc2,
            );
            head_b_state.step(
                &mut model.head_b,
                &base_snapshot.head_b,
                &batch_grads.head_b,
                lr,
                cfg.anchor_lambda,
                bc1,
                bc2,
            );
        }

        epoch_losses.push((epoch_loss_sum / epoch_count.max(1) as f64) as f32);
    }

    let init = loss_initial.unwrap_or(0.0);
    let final_loss = epoch_losses.last().copied().unwrap_or(init);
    FinetuneReport {
        loss_initial: init,
        loss_final: final_loss,
        epoch_losses,
        step_losses,
        total_steps: step_idx,
        num_samples: cached.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::model::RecBaseConfig;
    use crate::ocr::synth::{FontBank, RenderOptions};

    #[test]
    fn finetune_tail_decreases_ctc_loss_deterministically() {
        let vocab = Vocab::default_ascii();
        let cfg_model = RecBaseConfig::tiny_test(vocab.num_classes());
        let mut model = RecBase::random_init(cfg_model, 11);

        let bank = FontBank::bitmap_only();
        let texts = ["fn main() -> ()", "let x = 0;", "cargo test"];
        let samples: Vec<(LineImage, String)> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let img = bank.render_line(
                    t,
                    &RenderOptions {
                        dark_theme: i % 2 == 1,
                        apply_degradation: false,
                        ..Default::default()
                    },
                    100 + i as u64,
                );
                (img, (*t).to_string())
            })
            .collect();

        let cached = cache_prefix_features(&model, &samples, &vocab, 1);
        assert_eq!(cached.len(), 3);

        let ft_cfg = FinetuneConfig {
            freeze_blocks: 1,
            epochs: 6,
            batch_size: 3,
            learning_rate: 5e-3,
            min_lr: 1e-3,
            anchor_lambda: 1e-4,
            max_grad_norm: 5.0,
            seed: 42,
        };
        let report = finetune_tail(&mut model, &cached, &ft_cfg);
        assert!(
            report.loss_decreased(),
            "CTC loss should decrease: {} -> {}",
            report.loss_initial,
            report.loss_final
        );
    }
}
