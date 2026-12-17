//! Pure-Rust implementation of `PleIAs/Pleias-OCR` `RecFast` (`rec_base`, 2.79M params).
//!
//! Matches upstream `torch/models.py::RecFast(stem="ir1", d=192, nblocks=10, ncls=2595)`
//! to `< 1e-4` max absolute logit error, with zero Python and zero `unsafe`.
//!
//! Supports:
//! - Loading and saving `SafeTensors` (including PyTorch `I64` `num_batches_tracked` compatibility)
//! - Loading and saving native `.apr` v2 (`FP32` and `Q8`/INT8) via `aprender::format::v2`
//! - Split forward pass (`forward_prefix` + `forward_tail`) for frozen-stem feature caching
//! - Exact analytical backward pass through top `Conv1dBlock`s, `LayerNorm`, and CTC `head`

use crate::error::{CookbookError, Result};
use aprender::format::v2::{AprV2Metadata, AprV2Reader, AprV2Writer};
use aprender::format::AprV2DequantExt;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;

/// Model architecture configuration for `RecBase`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecBaseConfig {
    /// Number of CTC output classes (`2595` for upstream `rec_base`).
    pub ncls: usize,
    /// Hidden channel dimension (`192` for upstream `rec_base`).
    pub d: usize,
    /// Number of `Conv1dBlock` layers (`10` for upstream `rec_base`).
    pub nblocks: usize,
    /// Stem base channels (`48` for upstream `rec_base` `ir1` stem; `cin = stem_c * 4`).
    pub stem_c: usize,
    /// Depthwise 1D convolution kernel size (`9`).
    pub kernel_size: usize,
    /// `Conv1dBlock` expansion factor (`2`, so `m = d * exp = 384`).
    pub exp: usize,
    /// Squeeze-and-excitation reduction ratio (`4`, so `se_mid = m / 4 = 96`).
    pub se_red: usize,
}

impl RecBaseConfig {
    /// Canonical upstream `PleIAs/Pleias-OCR` `rec_base` configuration (2.79M params).
    #[must_use]
    pub fn pleias_rec_base() -> Self {
        Self {
            ncls: 2595,
            d: 192,
            nblocks: 10,
            stem_c: 48,
            kernel_size: 9,
            exp: 2,
            se_red: 4,
        }
    }

    /// Tiny configuration for fast, deterministic offline unit tests and CI recipes.
    #[must_use]
    pub fn tiny_test(ncls: usize) -> Self {
        Self {
            ncls,
            d: 16,
            nblocks: 2,
            stem_c: 4,
            kernel_size: 5,
            exp: 2,
            se_red: 4,
        }
    }
}

/// BatchNorm parameters stored in PyTorch naming convention.
#[derive(Debug, Clone)]
pub struct BatchNormParams {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub running_mean: Vec<f32>,
    pub running_var: Vec<f32>,
}

impl BatchNormParams {
    fn identity(c: usize) -> Self {
        Self {
            weight: vec![1.0; c],
            bias: vec![0.0; c],
            running_mean: vec![0.0; c],
            running_var: vec![1.0; c],
        }
    }

    /// Precompute per-channel eval-mode affine scale `weight / sqrt(var + eps)` and shift.
    #[inline]
    fn eval_scale_shift(&self, c: usize) -> (f32, f32) {
        let inv_std = 1.0 / (self.running_var[c] + BN_EPS).sqrt();
        let scale = self.weight[c] * inv_std;
        let shift = self.bias[c] - self.running_mean[c] * scale;
        (scale, shift)
    }
}

/// Inverted residual 2D block (`IR3`) used inside the `ir1` stem.
#[derive(Debug, Clone)]
pub struct Ir3Block {
    pub cin: usize,
    pub mid: usize,
    pub w0: Vec<f32>, // [mid, cin, 1, 1]
    pub bn0: BatchNormParams,
    pub w1: Vec<f32>, // [mid, 1, 3, 3]
    pub bn1: BatchNormParams,
    pub w2: Vec<f32>, // [cin, mid, 1, 1]
    pub bn2: BatchNormParams,
}

/// 1D depthwise + squeeze-and-excitation residual block (`Conv1dBlock`).
#[derive(Debug, Clone)]
pub struct Conv1dBlock {
    pub d: usize,
    pub m: usize,
    pub se_mid: usize,
    pub k: usize,
    pub dw_w: Vec<f32>, // [d, 1, k]
    pub dw_b: Vec<f32>, // [d]
    pub bn: BatchNormParams,
    pub up_w: Vec<f32>,   // [m, d]
    pub up_b: Vec<f32>,   // [m]
    pub se0_w: Vec<f32>,  // [se_mid, m]
    pub se0_b: Vec<f32>,  // [se_mid]
    pub se2_w: Vec<f32>,  // [m, se_mid]
    pub se2_b: Vec<f32>,  // [m]
    pub down_w: Vec<f32>, // [d, m]
    pub down_b: Vec<f32>, // [d]
}

/// Gradient accumulator for one `Conv1dBlock`.
#[derive(Debug, Clone)]
pub struct Conv1dBlockGrad {
    pub dw_w: Vec<f32>,
    pub dw_b: Vec<f32>,
    pub bn_w: Vec<f32>,
    pub bn_b: Vec<f32>,
    pub up_w: Vec<f32>,
    pub up_b: Vec<f32>,
    pub se0_w: Vec<f32>,
    pub se0_b: Vec<f32>,
    pub se2_w: Vec<f32>,
    pub se2_b: Vec<f32>,
    pub down_w: Vec<f32>,
    pub down_b: Vec<f32>,
}

impl Conv1dBlockGrad {
    /// Allocate a zero-initialized gradient buffer matching `blk`.
    #[must_use]
    pub fn zeros_like(blk: &Conv1dBlock) -> Self {
        Self {
            dw_w: vec![0.0; blk.dw_w.len()],
            dw_b: vec![0.0; blk.dw_b.len()],
            bn_w: vec![0.0; blk.bn.weight.len()],
            bn_b: vec![0.0; blk.bn.bias.len()],
            up_w: vec![0.0; blk.up_w.len()],
            up_b: vec![0.0; blk.up_b.len()],
            se0_w: vec![0.0; blk.se0_w.len()],
            se0_b: vec![0.0; blk.se0_b.len()],
            se2_w: vec![0.0; blk.se2_w.len()],
            se2_b: vec![0.0; blk.se2_b.len()],
            down_w: vec![0.0; blk.down_w.len()],
            down_b: vec![0.0; blk.down_b.len()],
        }
    }

    /// Accumulate another gradient buffer into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.dw_w, &other.dw_w);
        add_slice(&mut self.dw_b, &other.dw_b);
        add_slice(&mut self.bn_w, &other.bn_w);
        add_slice(&mut self.bn_b, &other.bn_b);
        add_slice(&mut self.up_w, &other.up_w);
        add_slice(&mut self.up_b, &other.up_b);
        add_slice(&mut self.se0_w, &other.se0_w);
        add_slice(&mut self.se0_b, &other.se0_b);
        add_slice(&mut self.se2_w, &other.se2_w);
        add_slice(&mut self.se2_b, &other.se2_b);
        add_slice(&mut self.down_w, &other.down_w);
        add_slice(&mut self.down_b, &other.down_b);
    }
}

/// Gradient accumulator for the trainable tail (`blocks[freeze_blocks..] + norm + head`).
#[derive(Debug, Clone)]
pub struct TailGrads {
    pub freeze_blocks: usize,
    pub blocks: Vec<Conv1dBlockGrad>,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub head_w: Vec<f32>,
    pub head_b: Vec<f32>,
}

impl TailGrads {
    /// Allocate zero gradients for all layers from `freeze_blocks` through `head`.
    #[must_use]
    pub fn zeros_like(model: &RecBase, freeze_blocks: usize) -> Self {
        let blocks = model.blocks[freeze_blocks..]
            .iter()
            .map(Conv1dBlockGrad::zeros_like)
            .collect();
        Self {
            freeze_blocks,
            blocks,
            norm_w: vec![0.0; model.norm_w.len()],
            norm_b: vec![0.0; model.norm_b.len()],
            head_w: vec![0.0; model.head_w.len()],
            head_b: vec![0.0; model.head_b.len()],
        }
    }

    /// Accumulate another `TailGrads` into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            a.add_assign(b);
        }
        add_slice(&mut self.norm_w, &other.norm_w);
        add_slice(&mut self.norm_b, &other.norm_b);
        add_slice(&mut self.head_w, &other.head_w);
        add_slice(&mut self.head_b, &other.head_b);
    }

    /// Scale all gradients by `factor` (e.g. `1.0 / batch_size`).
    pub fn scale(&mut self, factor: f32) {
        for b in &mut self.blocks {
            scale_slice(&mut b.dw_w, factor);
            scale_slice(&mut b.dw_b, factor);
            scale_slice(&mut b.bn_w, factor);
            scale_slice(&mut b.bn_b, factor);
            scale_slice(&mut b.up_w, factor);
            scale_slice(&mut b.up_b, factor);
            scale_slice(&mut b.se0_w, factor);
            scale_slice(&mut b.se0_b, factor);
            scale_slice(&mut b.se2_w, factor);
            scale_slice(&mut b.se2_b, factor);
            scale_slice(&mut b.down_w, factor);
            scale_slice(&mut b.down_b, factor);
        }
        scale_slice(&mut self.norm_w, factor);
        scale_slice(&mut self.norm_b, factor);
        scale_slice(&mut self.head_w, factor);
        scale_slice(&mut self.head_b, factor);
    }

    /// Global L2 norm across all trainable tail gradients.
    #[must_use]
    pub fn l2_norm(&self) -> f32 {
        let mut s = 0.0_f64;
        for b in &self.blocks {
            for sl in [
                &b.dw_w, &b.dw_b, &b.bn_w, &b.bn_b, &b.up_w, &b.up_b, &b.se0_w, &b.se0_b, &b.se2_w,
                &b.se2_b, &b.down_w, &b.down_b,
            ] {
                s += sl.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
            }
        }
        for sl in [&self.norm_w, &self.norm_b, &self.head_w, &self.head_b] {
            s += sl.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        }
        s.sqrt() as f32
    }
}

/// Complete `RecBase` (`RecFast` `ir1`) model.
#[derive(Debug, Clone)]
pub struct RecBase {
    pub config: RecBaseConfig,
    pub stem0_w: Vec<f32>, // [stem_c, 1, 16, 4]
    pub stem1_bn: BatchNormParams,
    pub stem3_ir3: Ir3Block,
    pub proj0_w: Vec<f32>, // [d, stem_c * 4]
    pub proj1_bn: BatchNormParams,
    pub blocks: Vec<Conv1dBlock>,
    pub norm_w: Vec<f32>, // [d]
    pub norm_b: Vec<f32>, // [d]
    pub head_w: Vec<f32>, // [ncls, d]
    pub head_b: Vec<f32>, // [ncls]
    pub ink_w: Vec<f32>,  // [2, d]
    pub ink_b: Vec<f32>,  // [2]
}

/// Forward pass outputs for a single line image.
#[derive(Debug, Clone)]
pub struct RecForwardOutput {
    /// CTC logits `[t_len, ncls]` (row-major).
    pub logits: Vec<f32>,
    /// Valid sequence length `t_len = clamp((width + 3) / 4, 1, t_pad)`.
    pub t_len: usize,
    /// Number of CTC classes.
    pub ncls: usize,
    /// Two-class ink logits `[2]`.
    pub ink: [f32; 2],
}

/// Quantization mode when exporting `.apr` v2 files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AprExportQuant {
    /// Full 32-bit floating point.
    Fp32,
    /// 8-bit integer quantization (`Q8`, ~4x smaller).
    Int8,
}

impl RecBase {
    /// Construct a deterministically initialized `RecBase` (for offline tests and recipes).
    #[must_use]
    pub fn random_init(config: RecBaseConfig, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut init_vec = |len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|_| rng.gen_range(-scale..scale)).collect()
        };

        let sc = config.stem_c;
        let mid_ir = sc * 2;
        let cin = sc * 4;
        let d = config.d;
        let m = d * config.exp;
        let se_mid = (m / config.se_red.max(1)).max(1);

        let stem0_w = init_vec(sc * 16 * 4, 0.08);
        let stem1_bn = BatchNormParams::identity(sc);
        let stem3_ir3 = Ir3Block {
            cin: sc,
            mid: mid_ir,
            w0: init_vec(mid_ir * sc, 0.08),
            bn0: BatchNormParams::identity(mid_ir),
            w1: init_vec(mid_ir * 9, 0.08),
            bn1: BatchNormParams::identity(mid_ir),
            w2: init_vec(sc * mid_ir, 0.08),
            bn2: BatchNormParams::identity(sc),
        };
        let proj0_w = init_vec(d * cin, 0.08);
        let proj1_bn = BatchNormParams::identity(d);

        let mut blocks = Vec::with_capacity(config.nblocks);
        for _ in 0..config.nblocks {
            blocks.push(Conv1dBlock {
                d,
                m,
                se_mid,
                k: config.kernel_size,
                dw_w: init_vec(d * config.kernel_size, 0.05),
                dw_b: vec![0.0; d],
                bn: BatchNormParams::identity(d),
                up_w: init_vec(m * d, 0.05),
                up_b: vec![0.0; m],
                se0_w: init_vec(se_mid * m, 0.05),
                se0_b: vec![0.0; se_mid],
                se2_w: init_vec(m * se_mid, 0.05),
                se2_b: vec![0.0; m],
                down_w: init_vec(d * m, 0.05),
                down_b: vec![0.0; d],
            });
        }

        Self {
            stem0_w,
            stem1_bn,
            stem3_ir3,
            proj0_w,
            proj1_bn,
            blocks,
            norm_w: vec![1.0; d],
            norm_b: vec![0.0; d],
            head_w: init_vec(config.ncls * d, 0.05),
            head_b: vec![0.0; config.ncls],
            ink_w: init_vec(2 * d, 0.05),
            ink_b: vec![0.0; 2],
            config,
        }
    }

    /// Total number of floating-point parameters (excluding PyTorch `num_batches_tracked`).
    #[must_use]
    pub fn param_count(&self) -> usize {
        let bn_len = |bn: &BatchNormParams| {
            bn.weight.len() + bn.bias.len() + bn.running_mean.len() + bn.running_var.len()
        };
        let blocks_len: usize = self
            .blocks
            .iter()
            .map(|b| {
                b.dw_w.len()
                    + b.dw_b.len()
                    + bn_len(&b.bn)
                    + b.up_w.len()
                    + b.up_b.len()
                    + b.se0_w.len()
                    + b.se0_b.len()
                    + b.se2_w.len()
                    + b.se2_b.len()
                    + b.down_w.len()
                    + b.down_b.len()
            })
            .sum();
        self.stem0_w.len()
            + bn_len(&self.stem1_bn)
            + self.stem3_ir3.w0.len()
            + bn_len(&self.stem3_ir3.bn0)
            + self.stem3_ir3.w1.len()
            + bn_len(&self.stem3_ir3.bn1)
            + self.stem3_ir3.w2.len()
            + bn_len(&self.stem3_ir3.bn2)
            + self.proj0_w.len()
            + bn_len(&self.proj1_bn)
            + blocks_len
            + self.norm_w.len()
            + self.norm_b.len()
            + self.head_w.len()
            + self.head_b.len()
            + self.ink_w.len()
            + self.ink_b.len()
    }

    /// Collect all F32 tensors in canonical PyTorch naming order.
    #[must_use]
    pub fn to_f32_tensors(&self) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
        let mut map = BTreeMap::new();
        let sc = self.config.stem_c;
        let mid_ir = self.stem3_ir3.mid;
        let d = self.config.d;
        let cin = sc * 4;

        map.insert(
            "stem.0.weight".to_string(),
            (vec![sc, 1, 16, 4], self.stem0_w.clone()),
        );
        insert_bn(&mut map, "stem.1", &self.stem1_bn);
        map.insert(
            "stem.3.f.0.weight".to_string(),
            (vec![mid_ir, sc, 1, 1], self.stem3_ir3.w0.clone()),
        );
        insert_bn(&mut map, "stem.3.f.1", &self.stem3_ir3.bn0);
        map.insert(
            "stem.3.f.3.weight".to_string(),
            (vec![mid_ir, 1, 3, 3], self.stem3_ir3.w1.clone()),
        );
        insert_bn(&mut map, "stem.3.f.4", &self.stem3_ir3.bn1);
        map.insert(
            "stem.3.f.6.weight".to_string(),
            (vec![sc, mid_ir, 1, 1], self.stem3_ir3.w2.clone()),
        );
        insert_bn(&mut map, "stem.3.f.7", &self.stem3_ir3.bn2);

        map.insert(
            "proj.0.weight".to_string(),
            (vec![d, cin, 1], self.proj0_w.clone()),
        );
        insert_bn(&mut map, "proj.1", &self.proj1_bn);

        for (i, blk) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            map.insert(
                format!("{p}.dw.weight"),
                (vec![blk.d, 1, blk.k], blk.dw_w.clone()),
            );
            map.insert(format!("{p}.dw.bias"), (vec![blk.d], blk.dw_b.clone()));
            insert_bn(&mut map, &format!("{p}.n"), &blk.bn);
            map.insert(
                format!("{p}.up.weight"),
                (vec![blk.m, blk.d, 1], blk.up_w.clone()),
            );
            map.insert(format!("{p}.up.bias"), (vec![blk.m], blk.up_b.clone()));
            map.insert(
                format!("{p}.se.0.weight"),
                (vec![blk.se_mid, blk.m, 1], blk.se0_w.clone()),
            );
            map.insert(
                format!("{p}.se.0.bias"),
                (vec![blk.se_mid], blk.se0_b.clone()),
            );
            map.insert(
                format!("{p}.se.2.weight"),
                (vec![blk.m, blk.se_mid, 1], blk.se2_w.clone()),
            );
            map.insert(format!("{p}.se.2.bias"), (vec![blk.m], blk.se2_b.clone()));
            map.insert(
                format!("{p}.down.weight"),
                (vec![blk.d, blk.m, 1], blk.down_w.clone()),
            );
            map.insert(format!("{p}.down.bias"), (vec![blk.d], blk.down_b.clone()));
        }

        map.insert("norm.weight".to_string(), (vec![d], self.norm_w.clone()));
        map.insert("norm.bias".to_string(), (vec![d], self.norm_b.clone()));
        map.insert(
            "head.weight".to_string(),
            (vec![self.config.ncls, d], self.head_w.clone()),
        );
        map.insert(
            "head.bias".to_string(),
            (vec![self.config.ncls], self.head_b.clone()),
        );
        map.insert("ink.weight".to_string(), (vec![2, d], self.ink_w.clone()));
        map.insert("ink.bias".to_string(), (vec![2], self.ink_b.clone()));

        map
    }

    /// Reconstruct `RecBase` from a map of named F32 tensors.
    pub fn from_f32_tensors(tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Result<Self> {
        let (config, m, se_mid) = parse_rec_base_config(tensors)?;
        let sc = config.stem_c;
        let d = config.d;
        let ncls = config.ncls;
        let nblocks = config.nblocks;
        let kernel_size = config.kernel_size;

        let stem0_w_v = checked_tensor_vec(tensors, "stem.0.weight", sc * 16 * 4)?;
        let stem1_bn = extract_bn(tensors, "stem.1", sc)?;
        let (ir_w0_sh, _) = tensors.get("stem.3.f.0.weight").ok_or_else(|| {
            CookbookError::invalid_format("missing tensor `stem.3.f.0.weight` in RecBase")
        })?;
        if ir_w0_sh.is_empty() || ir_w0_sh[0] == 0 {
            return Err(CookbookError::invalid_format(format!(
                "unexpected stem.3.f.0.weight shape: {ir_w0_sh:?}"
            )));
        }
        let mid_ir = ir_w0_sh[0];
        let stem3_ir3 = Ir3Block {
            cin: sc,
            mid: mid_ir,
            w0: checked_tensor_vec(tensors, "stem.3.f.0.weight", mid_ir * sc)?,
            bn0: extract_bn(tensors, "stem.3.f.1", mid_ir)?,
            w1: checked_tensor_vec(tensors, "stem.3.f.3.weight", mid_ir * 9)?,
            bn1: extract_bn(tensors, "stem.3.f.4", mid_ir)?,
            w2: checked_tensor_vec(tensors, "stem.3.f.6.weight", sc * mid_ir)?,
            bn2: extract_bn(tensors, "stem.3.f.7", sc)?,
        };

        let proj0_w = checked_tensor_vec(tensors, "proj.0.weight", d * sc * 4)?;
        let proj1_bn = extract_bn(tensors, "proj.1", d)?;

        let mut blocks = Vec::with_capacity(nblocks);
        for i in 0..nblocks {
            let p = format!("blocks.{i}");
            blocks.push(Conv1dBlock {
                d,
                m,
                se_mid,
                k: kernel_size,
                dw_w: checked_tensor_vec(tensors, &format!("{p}.dw.weight"), d * kernel_size)?,
                dw_b: checked_tensor_vec(tensors, &format!("{p}.dw.bias"), d)?,
                bn: extract_bn(tensors, &format!("{p}.n"), d)?,
                up_w: checked_tensor_vec(tensors, &format!("{p}.up.weight"), m * d)?,
                up_b: checked_tensor_vec(tensors, &format!("{p}.up.bias"), m)?,
                se0_w: checked_tensor_vec(tensors, &format!("{p}.se.0.weight"), se_mid * m)?,
                se0_b: checked_tensor_vec(tensors, &format!("{p}.se.0.bias"), se_mid)?,
                se2_w: checked_tensor_vec(tensors, &format!("{p}.se.2.weight"), m * se_mid)?,
                se2_b: checked_tensor_vec(tensors, &format!("{p}.se.2.bias"), m)?,
                down_w: checked_tensor_vec(tensors, &format!("{p}.down.weight"), d * m)?,
                down_b: checked_tensor_vec(tensors, &format!("{p}.down.bias"), d)?,
            });
        }

        Ok(Self {
            config,
            stem0_w: stem0_w_v,
            stem1_bn,
            stem3_ir3,
            proj0_w,
            proj1_bn,
            blocks,
            norm_w: checked_tensor_vec(tensors, "norm.weight", d)?,
            norm_b: checked_tensor_vec(tensors, "norm.bias", d)?,
            head_w: checked_tensor_vec(tensors, "head.weight", ncls * d)?,
            head_b: checked_tensor_vec(tensors, "head.bias", ncls)?,
            ink_w: checked_tensor_vec(tensors, "ink.weight", 2 * d)?,
            ink_b: checked_tensor_vec(tensors, "ink.bias", 2)?,
        })
    }

    /// Load `RecBase` from a `SafeTensors` file (automatically skipping PyTorch `I64` step counters).
    pub fn load_safetensors(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let bytes = std::fs::read(p).map_err(|e| {
            CookbookError::invalid_format(format!(
                "failed to read SafeTensors `{}`: {e}",
                p.display()
            ))
        })?;
        Self::from_safetensors_bytes(&bytes)
    }

    /// Parse `RecBase` from raw `SafeTensors` bytes.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(CookbookError::invalid_format(
                "SafeTensors buffer shorter than 8-byte header length".to_string(),
            ));
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().map_err(|_| {
            CookbookError::invalid_format("failed to read SafeTensors header length".to_string())
        })?) as usize;
        let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
            CookbookError::invalid_format("SafeTensors header length overflow".to_string())
        })?;
        if data_start > bytes.len() {
            return Err(CookbookError::invalid_format(
                "SafeTensors header extends beyond EOF".to_string(),
            ));
        }
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..data_start]).map_err(|e| {
                CookbookError::invalid_format(format!("invalid SafeTensors JSON header: {e}"))
            })?;

        let mut tensors = BTreeMap::new();
        for (name, val) in header {
            if name == "__metadata__" {
                continue;
            }
            if let Some(parsed) = parse_safetensors_f32_entry(&name, &val, bytes, data_start)? {
                tensors.insert(name, parsed);
            }
        }

        Self::from_f32_tensors(&tensors)
    }

    /// Save `RecBase` as a PyTorch-compatible `SafeTensors` file (including `I64` `num_batches_tracked`
    /// scalars so upstream `pleias_ocr` can load it with `strict=True`).
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_safetensors_bytes()?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path.as_ref(), bytes)?;
        Ok(())
    }

    /// Serialize `RecBase` to `SafeTensors` bytes.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        let f32_tensors = self.to_f32_tensors();
        let mut bn_prefixes = vec![
            "stem.1".to_string(),
            "stem.3.f.1".to_string(),
            "stem.3.f.4".to_string(),
            "stem.3.f.7".to_string(),
            "proj.1".to_string(),
        ];
        for i in 0..self.config.nblocks {
            bn_prefixes.push(format!("blocks.{i}.n"));
        }

        let mut header = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert("format".to_string(), serde_json::json!("pt"));
        meta.insert(
            "architecture".to_string(),
            serde_json::json!("pleias_rec_base"),
        );
        meta.insert("license".to_string(), serde_json::json!("MIT"));
        header.insert("__metadata__".to_string(), serde_json::Value::Object(meta));

        let mut data_buf: Vec<u8> = Vec::new();
        for (name, (shape, values)) in &f32_tensors {
            let start = data_buf.len();
            for &v in values {
                data_buf.extend_from_slice(&v.to_le_bytes());
            }
            let end = data_buf.len();
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        for prefix in &bn_prefixes {
            let start = data_buf.len();
            data_buf.extend_from_slice(&0_i64.to_le_bytes());
            let end = data_buf.len();
            header.insert(
                format!("{prefix}.num_batches_tracked"),
                serde_json::json!({
                    "dtype": "I64",
                    "shape": [],
                    "data_offsets": [start, end],
                }),
            );
        }

        let mut header_bytes = serde_json::to_vec(&header)
            .map_err(|e| CookbookError::Serialization(format!("SafeTensors header json: {e}")))?;
        // Pad JSON header with spaces to 8-byte alignment.
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data_buf);
        Ok(out)
    }

    /// Save `RecBase` as a native `.apr` v2 file (readable by `apr inspect`, `apr validate`,
    /// `apr stamp`, `apr publish`, and `RecBase::load_apr`).
    pub fn save_apr(
        &self,
        path: impl AsRef<Path>,
        quant: AprExportQuant,
        name: &str,
        description: &str,
        source: &str,
    ) -> Result<()> {
        let bytes = self.to_apr_bytes(quant, name, description, source)?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path.as_ref(), bytes)?;
        Ok(())
    }

    /// Serialize `RecBase` to `.apr` v2 bytes.
    pub fn to_apr_bytes(
        &self,
        quant: AprExportQuant,
        name: &str,
        description: &str,
        source: &str,
    ) -> Result<Vec<u8>> {
        let f32_tensors = self.to_f32_tensors();
        let param_count: u64 = f32_tensors.values().map(|(_, v)| v.len() as u64).sum();

        let mut metadata = AprV2Metadata::new("pleias_rec_base");
        metadata.architecture = Some("pleias_rec_base".to_string());
        metadata.name = Some(name.to_string());
        metadata.description = Some(description.to_string());
        metadata.author = Some("Pragmatic AI Labs (PAIML)".to_string());
        metadata.license = Some("MIT".to_string());
        metadata.source = Some(source.to_string());
        metadata.original_format = Some("safetensors".to_string());
        metadata.data_source = Some("apr-cookbook-synthetic-code-terminal".to_string());
        metadata.data_license = Some("MIT".to_string());
        metadata.version = Some("1.0.0".to_string());
        metadata.param_count = param_count;

        let mut writer = AprV2Writer::new(metadata);
        for (tname, (shape, values)) in f32_tensors {
            // Keep 1D norm/bias tensors in FP32 even under INT8 export to preserve CTC calibration.
            let use_q8 = quant == AprExportQuant::Int8 && shape.len() >= 2 && values.len() >= 64;
            if use_q8 {
                writer.add_q8_tensor(tname, shape, &values);
            } else {
                writer.add_f32_tensor(tname, shape, &values);
            }
        }
        writer
            .write()
            .map_err(|e| CookbookError::Aprender(format!("AprV2Writer failed: {e}")))
    }

    /// Load `RecBase` from a native `.apr` v2 file (FP32 or Q8/INT8).
    pub fn load_apr(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let bytes = std::fs::read(p).map_err(|e| {
            CookbookError::invalid_format(format!(
                "failed to read APR model `{}`: {e}",
                p.display()
            ))
        })?;
        Self::from_apr_bytes(&bytes)
    }

    /// Parse `RecBase` from `.apr` v2 bytes.
    pub fn from_apr_bytes(bytes: &[u8]) -> Result<Self> {
        let reader = AprV2Reader::from_bytes(bytes)
            .map_err(|e| CookbookError::Aprender(format!("AprV2Reader failed: {e}")))?;
        let mut tensors = BTreeMap::new();
        for name in reader.tensor_names() {
            let entry = reader
                .get_tensor(name)
                .ok_or_else(|| CookbookError::Aprender(format!("missing tensor entry `{name}`")))?;
            let data = reader.get_tensor_as_f32(name).ok_or_else(|| {
                CookbookError::Aprender(format!("failed to decode tensor `{name}` as f32"))
            })?;
            tensors.insert(name.to_string(), (entry.shape.clone(), data));
        }
        Self::from_f32_tensors(&tensors)
    }

    /// Run the full forward pass on a normalized grayscale line image `[64, w_pad]`
    /// where `w_pad = ((width + 3) / 4) * 4` and pixels are in `[0.0, 1.0]` (`1.0 - gray/255.0`).
    #[must_use]
    pub fn forward(&self, input: &[f32], width: usize, w_pad: usize) -> RecForwardOutput {
        let (feat, t_len, t_pad) = self.forward_prefix(input, width, w_pad, self.config.nblocks);
        self.forward_head_only(&feat, t_len, t_pad)
    }

    /// Run parallel batch inference over `(input, width, w_pad)` tuples via `rayon`.
    #[must_use]
    pub fn forward_batch(&self, batch: &[(Vec<f32>, usize, usize)]) -> Vec<RecForwardOutput> {
        batch
            .par_iter()
            .map(|(inp, w, wp)| self.forward(inp, *w, *wp))
            .collect()
    }

    /// Run `stem -> proj -> blocks[0..freeze_blocks]`.
    ///
    /// Returns `(feat, t_len, t_pad)` where `feat` has layout `[d, t_pad]` (channel-major).
    #[must_use]
    pub fn forward_prefix(
        &self,
        input: &[f32],
        width: usize,
        w_pad: usize,
        freeze_blocks: usize,
    ) -> (Vec<f32>, usize, usize) {
        let sc = self.config.stem_c;
        let t_pad = w_pad / 4;
        if t_pad == 0 || w_pad % 4 != 0 || input.len() < 64 * w_pad {
            return (Vec::new(), 0, 0);
        }
        let t_len = width.div_ceil(4).clamp(1, t_pad);

        // 1. stem.0: Conv2d(1 -> sc, k=(16, 4), s=(16, 4)) + BN + Hardswish -> [sc, 4, t_pad]
        let mut s0 = vec![0.0_f32; sc * 4 * t_pad];
        for oc in 0..sc {
            let (scale, shift) = self.stem1_bn.eval_scale_shift(oc);
            let w_base = oc * 64;
            for oh in 0..4 {
                let ih0 = oh * 16;
                for ow in 0..t_pad {
                    let iw0 = ow * 4;
                    let mut acc = 0.0_f32;
                    for kh in 0..16 {
                        let row = (ih0 + kh) * w_pad + iw0;
                        let kw_off = w_base + kh * 4;
                        acc += input[row] * self.stem0_w[kw_off]
                            + input[row + 1] * self.stem0_w[kw_off + 1]
                            + input[row + 2] * self.stem0_w[kw_off + 2]
                            + input[row + 3] * self.stem0_w[kw_off + 3];
                    }
                    s0[(oc * 4 + oh) * t_pad + ow] = hardswish(acc * scale + shift);
                }
            }
        }

        // 2. stem.3: IR3(sc -> mid -> sc) residual 2D block on [sc, 4, t_pad]
        let s1 = forward_ir3(&self.stem3_ir3, &s0, 4, t_pad);

        // 3. proj: reshape [sc, 4, t_pad] -> [sc*4, t_pad], Conv1d(cin -> d, k=1) + BN + Hardswish
        let cin = sc * 4;
        let d = self.config.d;
        let mut f = vec![0.0_f32; d * t_pad];
        for oc in 0..d {
            let (scale, shift) = self.proj1_bn.eval_scale_shift(oc);
            let w_row = &self.proj0_w[oc * cin..(oc + 1) * cin];
            let out_row = &mut f[oc * t_pad..(oc + 1) * t_pad];
            for t in 0..t_pad {
                let mut acc = 0.0_f32;
                for ic in 0..cin {
                    acc += w_row[ic] * s1[ic * t_pad + t];
                }
                out_row[t] = hardswish(acc * scale + shift);
            }
        }

        // 4. First `freeze_blocks` Conv1dBlocks.
        let n = freeze_blocks.min(self.blocks.len());
        for blk in &self.blocks[..n] {
            f = forward_conv1d_block(blk, &f, t_len, t_pad);
        }

        (f, t_len, t_pad)
    }

    /// Run `blocks[freeze_blocks..] -> norm -> head + ink` on cached prefix features `[d, t_pad]`.
    #[must_use]
    pub fn forward_tail(
        &self,
        prefix_feat: &[f32],
        t_len: usize,
        t_pad: usize,
        freeze_blocks: usize,
    ) -> RecForwardOutput {
        let freeze = freeze_blocks.min(self.blocks.len());
        let mut f = prefix_feat.to_vec();
        for blk in &self.blocks[freeze..] {
            f = forward_conv1d_block(blk, &f, t_len, t_pad);
        }
        self.forward_head_only(&f, t_len, t_pad)
    }

    fn forward_head_only(&self, f: &[f32], t_len: usize, t_pad: usize) -> RecForwardOutput {
        let d = self.config.d;
        let ncls = self.config.ncls;

        // Transpose valid frames [d, t_pad] -> [t_len, d] and apply LayerNorm(d).
        let mut normed = vec![0.0_f32; t_len * d];
        let mut emb = vec![0.0_f32; d];
        for t in 0..t_len {
            let mut mean = 0.0_f32;
            for c in 0..d {
                mean += f[c * t_pad + t];
            }
            mean /= d as f32;
            let mut var = 0.0_f32;
            for c in 0..d {
                let diff = f[c * t_pad + t] - mean;
                var += diff * diff;
            }
            var /= d as f32;
            let inv_std = 1.0 / (var + LN_EPS).sqrt();
            for c in 0..d {
                let v = (f[c * t_pad + t] - mean) * inv_std * self.norm_w[c] + self.norm_b[c];
                normed[t * d + c] = v;
                emb[c] += v;
            }
        }
        let inv_t = 1.0 / (t_len.max(1) as f32);
        for e in &mut emb {
            *e *= inv_t;
        }

        // Linear head [t_len, d] -> [t_len, ncls] using 4x-unrolled dot product.
        let mut logits = vec![0.0_f32; t_len * ncls];
        logits
            .par_chunks_mut(ncls)
            .enumerate()
            .for_each(|(t, l_row)| {
                let x_row = &normed[t * d..(t + 1) * d];
                for (o, out_logit) in l_row.iter_mut().enumerate().take(ncls) {
                    let w_row = &self.head_w[o * d..(o + 1) * d];
                    *out_logit = self.head_b[o] + dot_f32_unrolled(w_row, x_row);
                }
            });

        // Ink head [d] -> [2]
        let mut ink = [self.ink_b[0], self.ink_b[1]];
        for (o, ink_val) in ink.iter_mut().enumerate() {
            let w_row = &self.ink_w[o * d..(o + 1) * d];
            for (c, &w) in w_row.iter().enumerate().take(d) {
                *ink_val += w * emb[c];
            }
        }

        RecForwardOutput {
            logits,
            t_len,
            ncls,
            ink,
        }
    }

    /// Run `forward_tail` AND exact analytical backward pass through `head`, `norm`,
    /// and `blocks[freeze_blocks..]` given CTC targets.
    ///
    /// Returns `(ctc_loss, tail_grads)`.
    #[must_use]
    pub fn forward_tail_and_backward(
        &self,
        prefix_feat: &[f32],
        t_len: usize,
        t_pad: usize,
        freeze_blocks: usize,
        targets: &[usize],
    ) -> (f32, TailGrads) {
        let d = self.config.d;
        let ncls = self.config.ncls;
        let freeze = freeze_blocks.min(self.blocks.len());
        let mut grads = TailGrads::zeros_like(self, freeze);

        // 1. Forward through unfrozen Conv1dBlocks, saving activations.
        let mut caches = Vec::with_capacity(self.blocks.len() - freeze);
        let mut cur = prefix_feat.to_vec();
        for blk in &self.blocks[freeze..] {
            let (next, cache) = forward_conv1d_block_cached(blk, &cur, t_len, t_pad);
            caches.push(cache);
            cur = next;
        }

        // 2. LayerNorm + Linear head forward.
        let (x_hat, inv_stds, normed) =
            layernorm_forward_cached(&cur, t_len, t_pad, d, &self.norm_w, &self.norm_b);
        let logits = linear_head_forward(&normed, t_len, d, ncls, &self.head_w, &self.head_b);

        // 3. CTC loss + d(loss)/d(logits).
        let (loss, d_logits) = crate::ocr::ctc::ctc_loss_and_grad(&logits, t_len, ncls, targets);
        if loss == 0.0 {
            return (0.0, grads);
        }

        // 4. Backward through head and LayerNorm.
        let d_normed = linear_head_backward(
            &d_logits,
            &normed,
            t_len,
            d,
            ncls,
            &self.head_w,
            &mut grads.head_w,
            &mut grads.head_b,
        );
        let mut d_cur = layernorm_backward(
            &d_normed,
            &x_hat,
            &inv_stds,
            t_len,
            t_pad,
            d,
            &self.norm_w,
            &mut grads.norm_w,
            &mut grads.norm_b,
        );

        // 5. Backward through unfrozen Conv1dBlocks in reverse order.
        for idx in (0..caches.len()).rev() {
            let blk = &self.blocks[freeze + idx];
            d_cur = backward_conv1d_block(
                blk,
                &caches[idx],
                &d_cur,
                t_len,
                t_pad,
                &mut grads.blocks[idx],
            );
        }

        (loss, grads)
    }
}

#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let n = a.len().min(b.len());
    let chunks = n / 4;
    for i in 0..chunks {
        let k = i * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    let mut rem = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        rem += a[i] * b[i];
    }
    rem
}

#[inline]
fn hardswish(x: f32) -> f32 {
    x * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

#[inline]
fn hardswish_grad(x: f32) -> f32 {
    if x <= -3.0 {
        0.0
    } else if x >= 3.0 {
        1.0
    } else {
        (2.0 * x + 3.0) / 6.0
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (a, &b) in dst.iter_mut().zip(src.iter()) {
        *a += b;
    }
}

fn scale_slice(dst: &mut [f32], factor: f32) {
    for a in dst.iter_mut() {
        *a *= factor;
    }
}

fn insert_bn(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    prefix: &str,
    bn: &BatchNormParams,
) {
    let c = bn.weight.len();
    map.insert(format!("{prefix}.weight"), (vec![c], bn.weight.clone()));
    map.insert(format!("{prefix}.bias"), (vec![c], bn.bias.clone()));
    map.insert(
        format!("{prefix}.running_mean"),
        (vec![c], bn.running_mean.clone()),
    );
    map.insert(
        format!("{prefix}.running_var"),
        (vec![c], bn.running_var.clone()),
    );
}

fn parse_rec_base_config(
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<(RecBaseConfig, usize, usize)> {
    let get = |name: &str| -> Result<&(Vec<usize>, Vec<f32>)> {
        tensors.get(name).ok_or_else(|| {
            CookbookError::invalid_format(format!("missing tensor `{name}` in RecBase"))
        })
    };
    let (stem0_sh, _) = get("stem.0.weight")?;
    if stem0_sh.len() != 4 || stem0_sh[0] == 0 {
        return Err(CookbookError::invalid_format(format!(
            "unexpected stem.0.weight shape: {stem0_sh:?}"
        )));
    }
    let sc = stem0_sh[0];
    let (head_sh, _) = get("head.weight")?;
    if head_sh.len() != 2 || head_sh[0] == 0 || head_sh[1] == 0 {
        return Err(CookbookError::invalid_format(format!(
            "unexpected head.weight shape: {head_sh:?}"
        )));
    }
    let (ncls, d) = (head_sh[0], head_sh[1]);
    let mut nblocks = 0usize;
    while tensors.contains_key(&format!("blocks.{nblocks}.dw.weight")) {
        nblocks += 1;
    }
    if nblocks == 0 {
        return Err(CookbookError::invalid_format(
            "no Conv1dBlock tensors (`blocks.0.dw.weight`) found".to_string(),
        ));
    }
    let (dw0_sh, _) = get("blocks.0.dw.weight")?;
    let (up0_sh, _) = get("blocks.0.up.weight")?;
    let (se0_sh, _) = get("blocks.0.se.0.weight")?;
    if dw0_sh.len() < 3 || up0_sh.is_empty() || se0_sh.is_empty() || se0_sh[0] == 0 {
        return Err(CookbookError::invalid_format(
            "invalid Conv1dBlock tensor shapes".to_string(),
        ));
    }
    let (kernel_size, m, se_mid) = (dw0_sh[2], up0_sh[0], se0_sh[0]);
    validate_block_dims(kernel_size, m, d, se_mid)?;
    let cfg = RecBaseConfig {
        ncls,
        d,
        nblocks,
        stem_c: sc,
        kernel_size,
        exp: m / d,
        se_red: m / se_mid,
    };
    Ok((cfg, m, se_mid))
}

fn validate_block_dims(kernel_size: usize, m: usize, d: usize, se_mid: usize) -> Result<()> {
    if kernel_size == 0 || kernel_size % 2 == 0 || m == 0 || m % d != 0 || m % se_mid != 0 {
        return Err(CookbookError::invalid_format(format!(
            "invalid Conv1dBlock dims: k={kernel_size}, m={m}, d={d}, se_mid={se_mid}"
        )));
    }
    Ok(())
}

fn checked_tensor_vec(
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>> {
    let (_, data) = tensors
        .get(name)
        .ok_or_else(|| CookbookError::invalid_format(format!("missing tensor `{name}`")))?;
    if data.len() != expected_len {
        return Err(CookbookError::invalid_format(format!(
            "tensor `{name}` len {} != expected {expected_len}",
            data.len()
        )));
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(CookbookError::invalid_format(format!(
            "tensor `{name}` contains non-finite values"
        )));
    }
    Ok(data.clone())
}

fn extract_bn(
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    prefix: &str,
    expected_c: usize,
) -> Result<BatchNormParams> {
    let running_var = checked_tensor_vec(tensors, &format!("{prefix}.running_var"), expected_c)?;
    if running_var.iter().any(|&v| v < 0.0) {
        return Err(CookbookError::invalid_format(format!(
            "tensor `{prefix}.running_var` contains negative variance"
        )));
    }
    Ok(BatchNormParams {
        weight: checked_tensor_vec(tensors, &format!("{prefix}.weight"), expected_c)?,
        bias: checked_tensor_vec(tensors, &format!("{prefix}.bias"), expected_c)?,
        running_mean: checked_tensor_vec(tensors, &format!("{prefix}.running_mean"), expected_c)?,
        running_var,
    })
}

fn parse_safetensors_f32_entry(
    name: &str,
    val: &serde_json::Value,
    bytes: &[u8],
    data_start: usize,
) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
    let dtype = val
        .get("dtype")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if dtype != "F32" {
        return Ok(None);
    }
    let shape_arr = val
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| CookbookError::invalid_format(format!("missing shape for `{name}`")))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    let mut expected_elems = 1usize;
    for dim_val in shape_arr {
        let dim_u64 = dim_val
            .as_u64()
            .ok_or_else(|| CookbookError::invalid_format(format!("bad shape dim for `{name}`")))?;
        let dim = usize::try_from(dim_u64).map_err(|_| {
            CookbookError::invalid_format(format!("shape dim overflow for `{name}`"))
        })?;
        expected_elems = expected_elems.checked_mul(dim).ok_or_else(|| {
            CookbookError::invalid_format(format!("shape product overflow for `{name}`"))
        })?;
        shape.push(dim);
    }
    let offsets = val
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            CookbookError::invalid_format(format!("missing data_offsets for `{name}`"))
        })?;
    if offsets.len() != 2 {
        return Err(CookbookError::invalid_format(format!(
            "bad data_offsets for `{name}`"
        )));
    }
    let start_u64 = offsets[0]
        .as_u64()
        .ok_or_else(|| CookbookError::invalid_format(format!("bad start offset for `{name}`")))?;
    let end_u64 = offsets[1]
        .as_u64()
        .ok_or_else(|| CookbookError::invalid_format(format!("bad end offset for `{name}`")))?;
    let start = usize::try_from(start_u64).map_err(|_| {
        CookbookError::invalid_format(format!("start offset overflow for `{name}`"))
    })?;
    let end = usize::try_from(end_u64)
        .map_err(|_| CookbookError::invalid_format(format!("end offset overflow for `{name}`")))?;
    let abs_start = data_start
        .checked_add(start)
        .ok_or_else(|| CookbookError::invalid_format(format!("offset overflow for `{name}`")))?;
    let abs_end = data_start
        .checked_add(end)
        .ok_or_else(|| CookbookError::invalid_format(format!("offset overflow for `{name}`")))?;
    if abs_end > bytes.len() || end < start || (end - start) % 4 != 0 {
        return Err(CookbookError::invalid_format(format!(
            "out-of-bounds F32 slice for `{name}`"
        )));
    }
    if (end - start) / 4 != expected_elems {
        return Err(CookbookError::invalid_format(format!(
            "tensor `{name}` byte length does not match shape {shape:?}"
        )));
    }
    let slice = &bytes[abs_start..abs_end];
    let data = slice
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Some((shape, data)))
}

fn layernorm_forward_cached(
    cur: &[f32],
    t_len: usize,
    t_pad: usize,
    d: usize,
    norm_w: &[f32],
    norm_b: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut x_hat = vec![0.0_f32; t_len * d];
    let mut inv_stds = vec![0.0_f32; t_len];
    let mut normed = vec![0.0_f32; t_len * d];
    for t in 0..t_len {
        let mut mean = 0.0_f32;
        for c in 0..d {
            mean += cur[c * t_pad + t];
        }
        mean /= d as f32;
        let mut var = 0.0_f32;
        for c in 0..d {
            let diff = cur[c * t_pad + t] - mean;
            var += diff * diff;
        }
        var /= d as f32;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        inv_stds[t] = inv_std;
        for c in 0..d {
            let xh = (cur[c * t_pad + t] - mean) * inv_std;
            x_hat[t * d + c] = xh;
            normed[t * d + c] = xh * norm_w[c] + norm_b[c];
        }
    }
    (x_hat, inv_stds, normed)
}

fn linear_head_forward(
    normed: &[f32],
    t_len: usize,
    d: usize,
    ncls: usize,
    head_w: &[f32],
    head_b: &[f32],
) -> Vec<f32> {
    let mut logits = vec![0.0_f32; t_len * ncls];
    for t in 0..t_len {
        let x_row = &normed[t * d..(t + 1) * d];
        let l_row = &mut logits[t * ncls..(t + 1) * ncls];
        for o in 0..ncls {
            let w_row = &head_w[o * d..(o + 1) * d];
            l_row[o] = head_b[o] + dot_f32_unrolled(w_row, x_row);
        }
    }
    logits
}

fn linear_head_backward(
    d_logits: &[f32],
    normed: &[f32],
    t_len: usize,
    d: usize,
    ncls: usize,
    head_w: &[f32],
    grad_w: &mut [f32],
    grad_b: &mut [f32],
) -> Vec<f32> {
    let mut d_normed = vec![0.0_f32; t_len * d];
    for t in 0..t_len {
        let dl_row = &d_logits[t * ncls..(t + 1) * ncls];
        let x_row = &normed[t * d..(t + 1) * d];
        let dn_row = &mut d_normed[t * d..(t + 1) * d];
        for o in 0..ncls {
            let g = dl_row[o];
            if g == 0.0 {
                continue;
            }
            grad_b[o] += g;
            let gw_row = &mut grad_w[o * d..(o + 1) * d];
            let w_row = &head_w[o * d..(o + 1) * d];
            for c in 0..d {
                gw_row[c] += g * x_row[c];
                dn_row[c] += g * w_row[c];
            }
        }
    }
    d_normed
}

fn layernorm_backward(
    d_normed: &[f32],
    x_hat: &[f32],
    inv_stds: &[f32],
    t_len: usize,
    t_pad: usize,
    d: usize,
    norm_w: &[f32],
    grad_w: &mut [f32],
    grad_b: &mut [f32],
) -> Vec<f32> {
    let mut d_cur = vec![0.0_f32; d * t_pad];
    let inv_d = 1.0 / (d as f32);
    for t in 0..t_len {
        let dn = &d_normed[t * d..(t + 1) * d];
        let xh = &x_hat[t * d..(t + 1) * d];
        let mut sum_dy_w = 0.0_f32;
        let mut sum_dy_w_xh = 0.0_f32;
        for c in 0..d {
            grad_w[c] += dn[c] * xh[c];
            grad_b[c] += dn[c];
            let dy_w = dn[c] * norm_w[c];
            sum_dy_w += dy_w;
            sum_dy_w_xh += dy_w * xh[c];
        }
        let scale = inv_stds[t];
        for c in 0..d {
            let dy_w = dn[c] * norm_w[c];
            d_cur[c * t_pad + t] = scale * (dy_w - inv_d * (sum_dy_w + xh[c] * sum_dy_w_xh));
        }
    }
    d_cur
}

fn conv2d_1x1_bn_act(
    x: &[f32],
    w: &[f32],
    bn: &BatchNormParams,
    cin: usize,
    cout: usize,
    hw: usize,
    apply_hswish: bool,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; cout * hw];
    for oc in 0..cout {
        let (scale, shift) = bn.eval_scale_shift(oc);
        let w_row = &w[oc * cin..(oc + 1) * cin];
        let out_row = &mut out[oc * hw..(oc + 1) * hw];
        for p in 0..hw {
            let mut acc = 0.0_f32;
            for ic in 0..cin {
                acc += w_row[ic] * x[ic * hw + p];
            }
            let v = acc * scale + shift;
            out_row[p] = if apply_hswish { hardswish(v) } else { v };
        }
    }
    out
}

fn dw_conv2d_3x3_pixel(
    in_c: &[f32],
    kernel: &[f32],
    h: usize,
    w: usize,
    row: usize,
    col: usize,
) -> f32 {
    let mut acc = 0.0_f32;
    for kh in 0..3usize {
        let ir = row as isize + kh as isize - 1;
        if ir < 0 || ir >= h as isize {
            continue;
        }
        let ir_u = ir as usize;
        for kw in 0..3usize {
            let ic = col as isize + kw as isize - 1;
            if ic >= 0 && ic < w as isize {
                acc += in_c[ir_u * w + ic as usize] * kernel[kh * 3 + kw];
            }
        }
    }
    acc
}

fn forward_ir3(blk: &Ir3Block, x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let y0 = conv2d_1x1_bn_act(x, &blk.w0, &blk.bn0, blk.cin, blk.mid, hw, true);

    let mut y1 = vec![0.0_f32; blk.mid * hw];
    for c in 0..blk.mid {
        let (scale, shift) = blk.bn1.eval_scale_shift(c);
        let k_slice = &blk.w1[c * 9..(c + 1) * 9];
        let in_c = &y0[c * hw..(c + 1) * hw];
        let out_c = &mut y1[c * hw..(c + 1) * hw];
        for row in 0..h {
            for col in 0..w {
                let acc = dw_conv2d_3x3_pixel(in_c, k_slice, h, w, row, col);
                out_c[row * w + col] = hardswish(acc * scale + shift);
            }
        }
    }

    let mut out = conv2d_1x1_bn_act(&y1, &blk.w2, &blk.bn2, blk.mid, blk.cin, hw, false);
    add_slice(&mut out, x);
    out
}

fn forward_conv1d_block(blk: &Conv1dBlock, x: &[f32], t_len: usize, t_pad: usize) -> Vec<f32> {
    let (out, _) = forward_conv1d_block_cached(blk, x, t_len, t_pad);
    out
}

struct Conv1dBlockCache {
    x_masked: Vec<f32>, // [d, t_pad]
    dw_out: Vec<f32>,   // [d, t_pad]
    bn_out: Vec<f32>,   // [d, t_pad]
    up_pre: Vec<f32>,   // [m, t_pad]
    y_act: Vec<f32>,    // [m, t_pad]
    s_pool: Vec<f32>,   // [m]
    se0_pre: Vec<f32>,  // [se_mid]
    se0_act: Vec<f32>,  // [se_mid]
    se_gate: Vec<f32>,  // [m]
    y_gated: Vec<f32>,  // [m, t_pad]
}

fn dw_conv1d_bn_forward(blk: &Conv1dBlock, x_masked: &[f32], t_pad: usize) -> (Vec<f32>, Vec<f32>) {
    let d = blk.d;
    let half_k = blk.k / 2;
    let mut dw_out = vec![0.0_f32; d * t_pad];
    let mut bn_out = vec![0.0_f32; d * t_pad];
    for c in 0..d {
        let (scale, shift) = blk.bn.eval_scale_shift(c);
        let k_slice = &blk.dw_w[c * blk.k..(c + 1) * blk.k];
        let x_c = &x_masked[c * t_pad..(c + 1) * t_pad];
        let dw_c = &mut dw_out[c * t_pad..(c + 1) * t_pad];
        let bn_c = &mut bn_out[c * t_pad..(c + 1) * t_pad];
        let bias = blk.dw_b[c];
        for t in 0..t_pad {
            let mut acc = bias;
            for (ki, &kv) in k_slice.iter().enumerate() {
                let it = t as isize + ki as isize - half_k as isize;
                if it >= 0 && it < t_pad as isize {
                    acc += x_c[it as usize] * kv;
                }
            }
            dw_c[t] = acc;
            bn_c[t] = acc * scale + shift;
        }
    }
    (dw_out, bn_out)
}

fn up_hswish_pool_forward(
    blk: &Conv1dBlock,
    bn_out: &[f32],
    t_len: usize,
    t_pad: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = blk.d;
    let m = blk.m;
    let mut up_pre = vec![0.0_f32; m * t_pad];
    let mut y_act = vec![0.0_f32; m * t_pad];
    let mut s_pool = vec![0.0_f32; m];
    let inv_t = 1.0 / (t_len.max(1) as f32);
    for oc in 0..m {
        let w_row = &blk.up_w[oc * d..(oc + 1) * d];
        let bias = blk.up_b[oc];
        let pre_row = &mut up_pre[oc * t_pad..(oc + 1) * t_pad];
        let act_row = &mut y_act[oc * t_pad..(oc + 1) * t_pad];
        let mut pool_sum = 0.0_f32;
        for t in 0..t_pad {
            let mut acc = bias;
            for ic in 0..d {
                acc += w_row[ic] * bn_out[ic * t_pad + t];
            }
            let act = hardswish(acc);
            pre_row[t] = acc;
            act_row[t] = act;
            if t < t_len {
                pool_sum += act;
            }
        }
        s_pool[oc] = pool_sum * inv_t;
    }
    (up_pre, y_act, s_pool)
}

fn se_forward(blk: &Conv1dBlock, s_pool: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let m = blk.m;
    let se_mid = blk.se_mid;
    let mut se0_pre = vec![0.0_f32; se_mid];
    let mut se0_act = vec![0.0_f32; se_mid];
    for oc in 0..se_mid {
        let w_row = &blk.se0_w[oc * m..(oc + 1) * m];
        let mut acc = blk.se0_b[oc];
        for ic in 0..m {
            acc += w_row[ic] * s_pool[ic];
        }
        se0_pre[oc] = acc;
        se0_act[oc] = acc.max(0.0);
    }
    let mut se_gate = vec![0.0_f32; m];
    for (oc, gate) in se_gate.iter_mut().enumerate().take(m) {
        let w_row = &blk.se2_w[oc * se_mid..(oc + 1) * se_mid];
        let mut acc = blk.se2_b[oc];
        for ic in 0..se_mid {
            acc += w_row[ic] * se0_act[ic];
        }
        *gate = sigmoid(acc);
    }
    (se0_pre, se0_act, se_gate)
}

fn forward_conv1d_block_cached(
    blk: &Conv1dBlock,
    x: &[f32],
    t_len: usize,
    t_pad: usize,
) -> (Vec<f32>, Conv1dBlockCache) {
    let d = blk.d;
    let m = blk.m;

    let mut x_masked = vec![0.0_f32; d * t_pad];
    for c in 0..d {
        x_masked[c * t_pad..c * t_pad + t_len].copy_from_slice(&x[c * t_pad..c * t_pad + t_len]);
    }

    let (dw_out, bn_out) = dw_conv1d_bn_forward(blk, &x_masked, t_pad);
    let (up_pre, y_act, s_pool) = up_hswish_pool_forward(blk, &bn_out, t_len, t_pad);
    let (se0_pre, se0_act, se_gate) = se_forward(blk, &s_pool);

    let mut y_gated = vec![0.0_f32; m * t_pad];
    for oc in 0..m {
        let g = se_gate[oc];
        let src = &y_act[oc * t_pad..(oc + 1) * t_pad];
        let dst = &mut y_gated[oc * t_pad..(oc + 1) * t_pad];
        for t in 0..t_pad {
            dst[t] = src[t] * g;
        }
    }

    let mut out = vec![0.0_f32; d * t_pad];
    for oc in 0..d {
        let w_row = &blk.down_w[oc * m..(oc + 1) * m];
        let bias = blk.down_b[oc];
        let out_row = &mut out[oc * t_pad..(oc + 1) * t_pad];
        let x_row = &x[oc * t_pad..(oc + 1) * t_pad];
        for t in 0..t_pad {
            let mut acc = bias;
            for ic in 0..m {
                acc += w_row[ic] * y_gated[ic * t_pad + t];
            }
            out_row[t] = x_row[t] + acc;
        }
    }

    let cache = Conv1dBlockCache {
        x_masked,
        dw_out,
        bn_out,
        up_pre,
        y_act,
        s_pool,
        se0_pre,
        se0_act,
        se_gate,
        y_gated,
    };
    (out, cache)
}

fn down_conv1d_backward(
    blk: &Conv1dBlock,
    y_gated: &[f32],
    d_out: &[f32],
    t_pad: usize,
    grad: &mut Conv1dBlockGrad,
) -> Vec<f32> {
    let d = blk.d;
    let m = blk.m;
    let mut d_y_gated = vec![0.0_f32; m * t_pad];
    for oc in 0..d {
        let do_row = &d_out[oc * t_pad..(oc + 1) * t_pad];
        grad.down_b[oc] += do_row.iter().sum::<f32>();
        let w_row = &blk.down_w[oc * m..(oc + 1) * m];
        let gw_row = &mut grad.down_w[oc * m..(oc + 1) * m];
        for ic in 0..m {
            let yg_row = &y_gated[ic * t_pad..(ic + 1) * t_pad];
            let dyg_row = &mut d_y_gated[ic * t_pad..(ic + 1) * t_pad];
            let w_oi = w_row[ic];
            let mut w_acc = 0.0_f32;
            for t in 0..t_pad {
                let g = do_row[t];
                w_acc += g * yg_row[t];
                dyg_row[t] += g * w_oi;
            }
            gw_row[ic] += w_acc;
        }
    }
    d_y_gated
}

fn se_backward(
    blk: &Conv1dBlock,
    cache: &Conv1dBlockCache,
    d_y_gated: &[f32],
    t_len: usize,
    t_pad: usize,
    grad: &mut Conv1dBlockGrad,
) -> Vec<f32> {
    let m = blk.m;
    let se_mid = blk.se_mid;
    let mut d_y_act = vec![0.0_f32; m * t_pad];
    let mut d_se_gate = vec![0.0_f32; m];
    for c in 0..m {
        let g_se = cache.se_gate[c];
        let dyg = &d_y_gated[c * t_pad..(c + 1) * t_pad];
        let ya = &cache.y_act[c * t_pad..(c + 1) * t_pad];
        let dya = &mut d_y_act[c * t_pad..(c + 1) * t_pad];
        let mut sg_acc = 0.0_f32;
        for t in 0..t_pad {
            dya[t] = dyg[t] * g_se;
            sg_acc += dyg[t] * ya[t];
        }
        d_se_gate[c] = sg_acc;
    }

    let mut d_se0_act = vec![0.0_f32; se_mid];
    for (oc, &d_sg) in d_se_gate.iter().enumerate().take(m) {
        let g_sig = cache.se_gate[oc];
        let d_pre = d_sg * g_sig * (1.0 - g_sig);
        grad.se2_b[oc] += d_pre;
        let w_row = &blk.se2_w[oc * se_mid..(oc + 1) * se_mid];
        let gw_row = &mut grad.se2_w[oc * se_mid..(oc + 1) * se_mid];
        for ic in 0..se_mid {
            gw_row[ic] += d_pre * cache.se0_act[ic];
            d_se0_act[ic] += d_pre * w_row[ic];
        }
    }

    let mut d_s_pool = vec![0.0_f32; m];
    for (oc, &d_act) in d_se0_act.iter().enumerate().take(se_mid) {
        let d_pre = if cache.se0_pre[oc] > 0.0 { d_act } else { 0.0 };
        grad.se0_b[oc] += d_pre;
        let w_row = &blk.se0_w[oc * m..(oc + 1) * m];
        let gw_row = &mut grad.se0_w[oc * m..(oc + 1) * m];
        for ic in 0..m {
            gw_row[ic] += d_pre * cache.s_pool[ic];
            d_s_pool[ic] += d_pre * w_row[ic];
        }
    }

    let inv_t = 1.0 / (t_len.max(1) as f32);
    for c in 0..m {
        let add = d_s_pool[c] * inv_t;
        for v in &mut d_y_act[c * t_pad..c * t_pad + t_len] {
            *v += add;
        }
    }
    d_y_act
}

fn up_hswish_backward(
    blk: &Conv1dBlock,
    cache: &Conv1dBlockCache,
    d_y_act: &[f32],
    t_pad: usize,
    grad: &mut Conv1dBlockGrad,
) -> Vec<f32> {
    let d = blk.d;
    let m = blk.m;
    let mut d_bn_out = vec![0.0_f32; d * t_pad];
    for oc in 0..m {
        let dya = &d_y_act[oc * t_pad..(oc + 1) * t_pad];
        let pre = &cache.up_pre[oc * t_pad..(oc + 1) * t_pad];
        let mut d_pre = vec![0.0_f32; t_pad];
        let mut b_acc = 0.0_f32;
        for t in 0..t_pad {
            let g = dya[t] * hardswish_grad(pre[t]);
            d_pre[t] = g;
            b_acc += g;
        }
        grad.up_b[oc] += b_acc;

        let w_row = &blk.up_w[oc * d..(oc + 1) * d];
        let gw_row = &mut grad.up_w[oc * d..(oc + 1) * d];
        for ic in 0..d {
            let bn_row = &cache.bn_out[ic * t_pad..(ic + 1) * t_pad];
            let dbn_row = &mut d_bn_out[ic * t_pad..(ic + 1) * t_pad];
            let w_oi = w_row[ic];
            let mut w_acc = 0.0_f32;
            for t in 0..t_pad {
                let g = d_pre[t];
                w_acc += g * bn_row[t];
                dbn_row[t] += g * w_oi;
            }
            gw_row[ic] += w_acc;
        }
    }
    d_bn_out
}

fn bn_dw_backward(
    blk: &Conv1dBlock,
    cache: &Conv1dBlockCache,
    d_bn_out: &[f32],
    d_x: &mut [f32],
    t_len: usize,
    t_pad: usize,
    grad: &mut Conv1dBlockGrad,
) {
    let d = blk.d;
    let half_k = blk.k / 2;

    let mut d_dw_out = vec![0.0_f32; d * t_pad];
    for c in 0..d {
        let inv_std = 1.0 / (blk.bn.running_var[c] + BN_EPS).sqrt();
        let mean = blk.bn.running_mean[c];
        let scale = blk.bn.weight[c] * inv_std;
        let dbn = &d_bn_out[c * t_pad..(c + 1) * t_pad];
        let dw = &cache.dw_out[c * t_pad..(c + 1) * t_pad];
        let ddw = &mut d_dw_out[c * t_pad..(c + 1) * t_pad];
        let mut gw = 0.0_f32;
        let mut gb = 0.0_f32;
        for t in 0..t_pad {
            let g = dbn[t];
            gw += g * (dw[t] - mean) * inv_std;
            gb += g;
            ddw[t] = g * scale;
        }
        grad.bn_w[c] += gw;
        grad.bn_b[c] += gb;
    }

    for c in 0..d {
        let ddw = &d_dw_out[c * t_pad..(c + 1) * t_pad];
        let xm = &cache.x_masked[c * t_pad..(c + 1) * t_pad];
        let k_slice = &blk.dw_w[c * blk.k..(c + 1) * blk.k];
        let gk_slice = &mut grad.dw_w[c * blk.k..(c + 1) * blk.k];
        let dx_c = &mut d_x[c * t_pad..(c + 1) * t_pad];

        let mut b_acc = 0.0_f32;
        for (t, &g) in ddw.iter().enumerate() {
            b_acc += g;
            for ki in 0..blk.k {
                let it = t as isize + ki as isize - half_k as isize;
                if it >= 0 && it < t_pad as isize {
                    let it_u = it as usize;
                    gk_slice[ki] += g * xm[it_u];
                    if it_u < t_len {
                        dx_c[it_u] += g * k_slice[ki];
                    }
                }
            }
        }
        grad.dw_b[c] += b_acc;
    }
}

fn backward_conv1d_block(
    blk: &Conv1dBlock,
    cache: &Conv1dBlockCache,
    d_out: &[f32],
    t_len: usize,
    t_pad: usize,
    grad: &mut Conv1dBlockGrad,
) -> Vec<f32> {
    let mut d_x = d_out.to_vec();
    let d_y_gated = down_conv1d_backward(blk, &cache.y_gated, d_out, t_pad, grad);
    let d_y_act = se_backward(blk, cache, &d_y_gated, t_len, t_pad, grad);
    let d_bn_out = up_hswish_backward(blk, cache, &d_y_act, t_pad, grad);
    bn_dw_backward(blk, cache, &d_bn_out, &mut d_x, t_len, t_pad, grad);
    d_x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_and_apr_v2_roundtrip_preserve_logits() {
        let cfg = RecBaseConfig::tiny_test(16);
        let model = RecBase::random_init(cfg, 42);
        let width = 32;
        let w_pad = 32;
        let input: Vec<f32> = (0..64 * w_pad)
            .map(|i| ((i as f32 * 0.013).sin() + 1.0) * 0.5)
            .collect();
        let ref_out = model.forward(&input, width, w_pad);

        // SafeTensors roundtrip (bit-exact)
        let st_bytes = model.to_safetensors_bytes().expect("to_safetensors");
        let model_st = RecBase::from_safetensors_bytes(&st_bytes).expect("from_safetensors");
        let st_out = model_st.forward(&input, width, w_pad);
        let max_st_err = ref_out
            .logits
            .iter()
            .zip(st_out.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_st_err < 1e-6, "SafeTensors roundtrip err={max_st_err}");

        // APR v2 FP32 roundtrip (bit-exact)
        let apr_fp32 = model
            .to_apr_bytes(AprExportQuant::Fp32, "test", "desc", "unit")
            .expect("to_apr fp32");
        let model_apr = RecBase::from_apr_bytes(&apr_fp32).expect("from_apr fp32");
        let apr_out = model_apr.forward(&input, width, w_pad);
        let max_apr_err = ref_out
            .logits
            .iter()
            .zip(apr_out.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_apr_err < 1e-6, "APR FP32 roundtrip err={max_apr_err}");

        // APR v2 INT8 roundtrip (smaller file, bounded quantization error)
        let apr_q8 = model
            .to_apr_bytes(AprExportQuant::Int8, "test-q8", "desc", "unit")
            .expect("to_apr q8");
        assert!(apr_q8.len() < apr_fp32.len());
        let model_q8 = RecBase::from_apr_bytes(&apr_q8).expect("from_apr q8");
        let q8_out = model_q8.forward(&input, width, w_pad);
        let max_q8_err = ref_out
            .logits
            .iter()
            .zip(q8_out.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_q8_err < 0.05, "APR Q8 roundtrip err={max_q8_err}");
    }

    #[test]
    fn tail_backward_matches_finite_differences() {
        let cfg = RecBaseConfig::tiny_test(8);
        let model = RecBase::random_init(cfg, 7);
        let width = 32;
        let w_pad = 32;
        let input: Vec<f32> = (0..64 * w_pad)
            .map(|i| ((i as f32 * 0.021).cos() + 1.0) * 0.5)
            .collect();
        let freeze = 1; // freeze block 0, train block 1 + norm + head
        let (prefix, t_len, t_pad) = model.forward_prefix(&input, width, w_pad, freeze);
        let targets = [2usize, 3, 4];

        let (loss, grads) =
            model.forward_tail_and_backward(&prefix, t_len, t_pad, freeze, &targets);
        assert!(loss > 0.0 && loss.is_finite());

        let eps = 1e-3_f32;
        let eval_loss = |m: &RecBase| -> f32 {
            let out = m.forward_tail(&prefix, t_len, t_pad, freeze);
            crate::ocr::ctc::ctc_loss_and_grad(&out.logits, out.t_len, out.ncls, &targets).0
        };

        // Check head_w[0], norm_w[0], block.down_w[0], block.se2_w[0], block.up_w[0], block.dw_w[0]
        let checks: Vec<(&str, f32, f32)> = {
            let mut v = Vec::new();
            let mut m = model.clone();
            m.head_w[0] += eps;
            let lp = eval_loss(&m);
            m.head_w[0] -= 2.0 * eps;
            let lm = eval_loss(&m);
            v.push(("head_w[0]", grads.head_w[0], (lp - lm) / (2.0 * eps)));

            let mut m = model.clone();
            m.norm_w[0] += eps;
            let lp = eval_loss(&m);
            m.norm_w[0] -= 2.0 * eps;
            let lm = eval_loss(&m);
            v.push(("norm_w[0]", grads.norm_w[0], (lp - lm) / (2.0 * eps)));

            let mut m = model.clone();
            m.blocks[1].down_w[0] += eps;
            let lp = eval_loss(&m);
            m.blocks[1].down_w[0] -= 2.0 * eps;
            let lm = eval_loss(&m);
            v.push((
                "blocks[1].down_w[0]",
                grads.blocks[0].down_w[0],
                (lp - lm) / (2.0 * eps),
            ));

            let mut m = model.clone();
            m.blocks[1].up_w[0] += eps;
            let lp = eval_loss(&m);
            m.blocks[1].up_w[0] -= 2.0 * eps;
            let lm = eval_loss(&m);
            v.push((
                "blocks[1].up_w[0]",
                grads.blocks[0].up_w[0],
                (lp - lm) / (2.0 * eps),
            ));

            let mut m = model.clone();
            m.blocks[1].dw_w[2] += eps;
            let lp = eval_loss(&m);
            m.blocks[1].dw_w[2] -= 2.0 * eps;
            let lm = eval_loss(&m);
            v.push((
                "blocks[1].dw_w[2]",
                grads.blocks[0].dw_w[2],
                (lp - lm) / (2.0 * eps),
            ));
            v
        };

        for (name, ana, num) in checks {
            let err = (ana - num).abs();
            assert!(
                err < 3e-3,
                "grad check failed for {name}: analytical={ana}, numerical={num}, err={err}"
            );
        }
    }
}
