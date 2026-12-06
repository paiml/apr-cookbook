//! # Recipe: Build Your Own Verified Game Studio (`.apr` AI Policy + Contract Gates)
//!
//! Demonstrates a deterministic fixed-timestep Game Studio driven by a signed
//! `.apr` (`APR2`) `PolicyMlp` AI opponent with real-time contract enforcement:
//! - Signed & LZ4-compressed `.apr` policy weights (`6 -> 8 tanh -> 4 sigmoid`)
//!   loaded via `BundledModelV2` with Ed25519 + SHA-256 verification
//! - Fixed-timestep (`1/60 s`) Arena + 4-pillar Gothic Boss loop
//! - Provable invariants verified every tick: spatial bounds, kinetic energy
//!   conservation, circle-circle pillar exclusion, analytical ray-cylinder LOS
//!   occlusion, relic conservation, and bounded episode termination
//! - `Break-It` mutant injection proving every gate catches planted defects
//! - Emits a `pv validate`-passing `kind: simulation` YAML contract
//!
//! Contract: contracts/verified-game-studio-v1.yaml
//!
//! ## Run Command
//! ```bash
//! cargo run --example wasm_verified_game_studio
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
//! - Meyer, B. (1992). *Applying 'Design by Contract'*. IEEE Computer. DOI: 10.1109/2.161279
//! - Silver, D. et al. (2016). *Mastering the game of Go with deep neural networks and tree search*. Nature. DOI: 10.1038/nature16961

use apr_cookbook::prelude::*;
use ed25519_dalek::SigningKey;
use provable_contracts::schema::{parse_contract_str, validate_contract};
use sha2::{Digest, Sha256};
use std::fs;

const FIXED_DT: f64 = 1.0 / 60.0;
const ARENA_HALF: f64 = 12.0;
const PLAYER_RADIUS: f64 = 0.8;
const BOSS_RADIUS: f64 = 1.2;
const BALL_RADIUS: f64 = 0.35;
const PILLAR_RADIUS: f64 = 0.9;
const BOSS_MAX_SPEED: f64 = 6.5;
const BALL_SPEED_V0: f64 = 8.0;
const MAX_BEAM_RANGE: f64 = 40.0;
const RELIC_TOTAL: u8 = 3;
const MAX_TICKS: u32 = 900;

const INPUT_DIM: usize = 6;
const HIDDEN_DIM: usize = 8;
const OUTPUT_DIM: usize = 4;
const WEIGHT_COUNT: usize =
    INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM;

const PILLARS: [(f64, f64); 4] = [(-4.5, -4.5), (4.5, -4.5), (-4.5, 4.5), (4.5, 4.5)];

/// Compact `6 -> 8 tanh -> 4 sigmoid` policy network (92 `f32` weights = 368 B).
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyMlp {
    pub weights: [f32; WEIGHT_COUNT],
}

impl PolicyMlp {
    /// Deterministic opponent pursuit + flanking policy weights.
    #[must_use]
    pub fn preset_opponent(seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        if s == 0 {
            s = 0x517c_c1b7_2722_0a95;
        }
        let mut weights = [0.0_f32; WEIGHT_COUNT];
        for (i, w) in weights.iter_mut().enumerate() {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / 16_777_216.0;
            *w = (u - 0.5) * 0.6;
            if i == 0 || i == 7 {
                *w += 0.35;
            }
        }
        Self { weights }
    }

    /// Run forward inference producing 4 sigmoid action probabilities in `(0, 1)`.
    #[must_use]
    pub fn forward(&self, obs: &[f64; INPUT_DIM]) -> [f64; OUTPUT_DIM] {
        let w1_len = INPUT_DIM * HIDDEN_DIM;
        let b1_off = w1_len;
        let w2_off = b1_off + HIDDEN_DIM;
        let b2_off = w2_off + HIDDEN_DIM * OUTPUT_DIM;

        let mut hidden = [0.0_f64; HIDDEN_DIM];
        for (i, h) in hidden.iter_mut().enumerate() {
            let mut acc = f64::from(self.weights[b1_off + i]);
            for (k, &x) in obs.iter().enumerate() {
                acc += f64::from(self.weights[i * INPUT_DIM + k]) * x;
            }
            *h = acc.tanh();
        }
        let mut out = [0.0_f64; OUTPUT_DIM];
        for (j, slot) in out.iter_mut().enumerate() {
            let mut acc = f64::from(self.weights[b2_off + j]);
            for (i, &h) in hidden.iter().enumerate() {
                acc += f64::from(self.weights[w2_off + j * HIDDEN_DIM + i]) * h;
            }
            *slot = 1.0 / (1.0 + (-acc.clamp(-30.0, 30.0)).exp());
        }
        out
    }

    /// Encode into a signed, LZ4-compressed `.apr` (`APR2`) bundle.
    #[must_use]
    pub fn encode_signed_apr(&self, signing_key: &[u8; 32]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(WEIGHT_COUNT * 4);
        for &w in &self.weights {
            let clean = if w.is_finite() { w } else { 0.0 };
            raw.extend_from_slice(&clean.to_le_bytes());
        }
        ModelBundleV2::new()
            .with_name("studio-opponent-policy")
            .with_description("6-8-4 deterministic opponent PolicyMlp")
            .with_compression(Compression::Lz4)
            .with_quantization(Quantization::FP32)
            .add_tensor("policy.mlp.weights", vec![WEIGHT_COUNT], raw)
            .sign(signing_key)
            .build()
    }

    /// Decode, verify pinned Ed25519 pubkey + header/index integrity + optional SHA-256, and extract weights.
    pub fn decode_verified_apr(
        bytes: &[u8],
        expected_sha256: Option<&str>,
        trusted_pubkey: &[u8; 32],
    ) -> Result<Self> {
        let payload_offset = Self::verify_apr_header(bytes, expected_sha256, trusted_pubkey)?;
        let model = Self::verify_signed_model(bytes, payload_offset)?;
        Self::extract_f32_weights(&model.decompress()?)
    }

    fn verify_apr_header(
        bytes: &[u8],
        expected_sha256: Option<&str>,
        trusted_pubkey: &[u8; 32],
    ) -> Result<usize> {
        const MAX_APR_BYTES: usize = 1024 * 1024;
        if bytes.len() < 160 || bytes.len() > MAX_APR_BYTES {
            return Err(CookbookError::invalid_format(
                "APR2 policy size outside safe bounds",
            ));
        }
        if let Some(expected) = expected_sha256 {
            let actual = sha256_hex(bytes);
            if actual != expected {
                return Err(CookbookError::invalid_format(format!(
                    "APR2 SHA-256 mismatch: expected {expected}, got {actual}"
                )));
            }
        }
        if bytes[24] != 1 || &bytes[128..160] != trusted_pubkey {
            return Err(CookbookError::invalid_format(
                "APR2 signer public key does not match trusted authority",
            ));
        }
        let payload_offset =
            u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let payload_size =
            u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let payload_end = payload_offset
            .checked_add(payload_size)
            .ok_or_else(|| CookbookError::invalid_format("APR2 header payload length overflow"))?;
        if payload_offset < 160 || payload_end > bytes.len() {
            return Err(CookbookError::invalid_format(
                "APR2 header offsets out of bounds",
            ));
        }
        Ok(payload_offset)
    }

    fn verify_signed_model(bytes: &[u8], payload_offset: usize) -> Result<BundledModelV2> {
        let model = BundledModelV2::from_bytes(bytes)?;
        if model.signature_valid() != Some(true) {
            return Err(CookbookError::invalid_format(
                "APR2 policy must carry a valid Ed25519 signature",
            ));
        }
        if model.compression() != Compression::Lz4
            || model.quantization() != Quantization::FP32
            || model.tensor_count() != 1
        {
            return Err(CookbookError::invalid_format(
                "APR2 header compression/quantization/tensor_count tampered",
            ));
        }
        Self::verify_single_tensor_index(&bytes[160..payload_offset])?;
        Ok(model)
    }

    fn extract_f32_weights(raw: &[u8]) -> Result<Self> {
        if raw.len() != WEIGHT_COUNT * 4 {
            return Err(CookbookError::invalid_format(format!(
                "policy weight payload length {} != {}",
                raw.len(),
                WEIGHT_COUNT * 4
            )));
        }
        let mut weights = [0.0_f32; WEIGHT_COUNT];
        for (i, chunk) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(CookbookError::invalid_format(
                    "non-finite weight in APR2 policy",
                ));
            }
            weights[i] = v;
        }
        Ok(Self { weights })
    }

    fn verify_single_tensor_index(index: &[u8]) -> Result<()> {
        let name = b"policy.mlp.weights";
        let expected_len = 4 + name.len() + 4 + 8 + 8 + 8 + 1;
        if index.len() != expected_len {
            return Err(CookbookError::invalid_format(
                "APR2 tensor index length mismatch",
            ));
        }
        let name_len = u32::from_le_bytes([index[0], index[1], index[2], index[3]]) as usize;
        if name_len != name.len() || &index[4..4 + name.len()] != name {
            return Err(CookbookError::invalid_format("APR2 tensor name mismatch"));
        }
        let pos = 4 + name.len();
        let rank = u32::from_le_bytes([index[pos], index[pos + 1], index[pos + 2], index[pos + 3]]);
        let dim0 = u64::from_le_bytes(
            index[pos + 4..pos + 12]
                .try_into()
                .map_err(|_| CookbookError::invalid_format("bad tensor shape"))?,
        );
        let t_off = u64::from_le_bytes(
            index[pos + 12..pos + 20]
                .try_into()
                .map_err(|_| CookbookError::invalid_format("bad tensor offset"))?,
        );
        let t_len = u64::from_le_bytes(
            index[pos + 20..pos + 28]
                .try_into()
                .map_err(|_| CookbookError::invalid_format("bad tensor len"))?,
        );
        let dtype = index[pos + 28];
        if rank != 1
            || dim0 != WEIGHT_COUNT as u64
            || t_off != 0
            || t_len != (WEIGHT_COUNT * 4) as u64
            || dtype != 0
        {
            return Err(CookbookError::invalid_format(
                "APR2 tensor index metadata tampered",
            ));
        }
        Ok(())
    }
}

/// Break-It mutants corresponding 1-to-1 with the studio contract gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mutant {
    None,
    DisableBounds,
    SurgeEnergy,
    DisablePillarPushout,
    BypassLosOcclusion,
    DropRelicCounter,
}

/// Episode termination status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpisodeState {
    Playing,
    Victory,
    BoundedTimeout,
}

/// Contract verdicts evaluated at every simulation tick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateReport {
    pub bounds_ok: bool,
    pub energy_ok: bool,
    pub pillar_ok: bool,
    pub los_ok: bool,
    pub termination_ok: bool,
}

impl GateReport {
    /// True iff all 5 game studio contracts hold simultaneously.
    #[must_use]
    pub fn all_pass(&self) -> bool {
        self.bounds_ok && self.energy_ok && self.pillar_ok && self.los_ok && self.termination_ok
    }
}

/// Deterministic fixed-timestep Arena + Boss simulation.
#[derive(Debug, Clone)]
pub struct ArenaSim {
    pub tick: u32,
    pub state: EpisodeState,
    pub player_x: f64,
    pub player_z: f64,
    pub boss_x: f64,
    pub boss_z: f64,
    pub boss_vx: f64,
    pub boss_vz: f64,
    pub boss_hp: u8,
    pub ball_x: f64,
    pub ball_z: f64,
    pub ball_vx: f64,
    pub ball_vz: f64,
    pub relics_active: u8,
    pub relics_collected: u8,
    pub los_violated: bool,
    pub mutant: Mutant,
}

impl ArenaSim {
    /// Construct initial symmetric arena state.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let angle = ((seed % 360) as f64).to_radians();
        let dir_x = angle.cos();
        let dir_z = angle.sin();
        let norm = dir_x.hypot(dir_z).max(1e-9);
        Self {
            tick: 0,
            state: EpisodeState::Playing,
            player_x: -7.5,
            player_z: 0.0,
            boss_x: 7.5,
            boss_z: 0.0,
            boss_vx: 0.0,
            boss_vz: 0.0,
            boss_hp: 3,
            ball_x: 0.0,
            ball_z: 1.5,
            ball_vx: BALL_SPEED_V0 * (dir_x / norm),
            ball_vz: BALL_SPEED_V0 * (dir_z / norm),
            relics_active: RELIC_TOTAL,
            relics_collected: 0,
            los_violated: false,
            mutant: Mutant::None,
        }
    }

    fn clamp_box(x: f64, z: f64, r: f64) -> (f64, f64) {
        let lim = ARENA_HALF - r;
        (x.clamp(-lim, lim), z.clamp(-lim, lim))
    }

    fn push_out_pillars(x: &mut f64, z: &mut f64, r: f64) {
        let min_d = r + PILLAR_RADIUS;
        for &(px, pz) in &PILLARS {
            let dx = *x - px;
            let dz = *z - pz;
            let dist = dx.hypot(dz);
            if dist < min_d {
                let (nx, nz) = if dist > 1e-9 {
                    (dx / dist, dz / dist)
                } else {
                    (1.0, 0.0)
                };
                *x = px + nx * (min_d + 1e-4);
                *z = pz + nz * (min_d + 1e-4);
            }
        }
    }

    /// Ray-circle intersection distance `t >= 0` for beam LOS check.
    #[must_use]
    pub fn ray_circle_t(
        ox: f64,
        oz: f64,
        dx: f64,
        dz: f64,
        cx: f64,
        cz: f64,
        r: f64,
    ) -> Option<f64> {
        let fx = ox - cx;
        let fz = oz - cz;
        let b = 2.0 * (fx * dx + fz * dz);
        let c = fx * fx + fz * fz - r * r;
        let disc = b * b - 4.0 * c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let t1 = (-b - sqrt_d) * 0.5;
        let t2 = (-b + sqrt_d) * 0.5;
        if t1 >= 0.0 {
            Some(t1)
        } else if t2 >= 0.0 {
            Some(0.0)
        } else {
            None
        }
    }

    /// Fire analytical Sunlight beam from player toward boss; pillars occlude unless mutated.
    pub fn fire_sunlight_beam(&mut self) -> bool {
        let vx = self.boss_x - self.player_x;
        let vz = self.boss_z - self.player_z;
        let len = vx.hypot(vz).max(1e-9);
        let dx = vx / len;
        let dz = vz / len;

        let t_boss = Self::ray_circle_t(
            self.player_x,
            self.player_z,
            dx,
            dz,
            self.boss_x,
            self.boss_z,
            BOSS_RADIUS,
        );
        let t_pillar = PILLARS
            .iter()
            .filter_map(|&(px, pz)| {
                Self::ray_circle_t(self.player_x, self.player_z, dx, dz, px, pz, PILLAR_RADIUS)
            })
            .fold(f64::INFINITY, f64::min);

        let Some(tb) = t_boss else { return false };
        if tb > MAX_BEAM_RANGE {
            return false;
        }
        if tb >= t_pillar {
            if self.mutant == Mutant::BypassLosOcclusion {
                self.los_violated = true;
                self.boss_hp = self.boss_hp.saturating_sub(1);
                if self.boss_hp == 0 {
                    self.state = EpisodeState::Victory;
                }
                return true;
            }
            return false;
        }
        self.boss_hp = self.boss_hp.saturating_sub(1);
        if self.boss_hp == 0 {
            self.state = EpisodeState::Victory;
        }
        true
    }

    /// Advance exactly one deterministic `1/60 s` step with `.apr` opponent policy.
    pub fn step(&mut self, policy: &PolicyMlp) {
        if self.state != EpisodeState::Playing {
            return;
        }
        self.tick += 1;

        let obs = [
            self.player_x / ARENA_HALF,
            self.player_z / ARENA_HALF,
            self.boss_x / ARENA_HALF,
            self.boss_z / ARENA_HALF,
            self.ball_x / ARENA_HALF,
            self.ball_z / ARENA_HALF,
        ];
        let act = policy.forward(&obs);
        let raw_vx = (act[0] - act[1]) * BOSS_MAX_SPEED;
        let raw_vz = (act[2] - act[3]) * BOSS_MAX_SPEED;
        let spd = raw_vx.hypot(raw_vz);
        if spd > BOSS_MAX_SPEED {
            let scale = BOSS_MAX_SPEED / spd;
            self.boss_vx = raw_vx * scale;
            self.boss_vz = raw_vz * scale;
        } else {
            self.boss_vx = raw_vx;
            self.boss_vz = raw_vz;
        }
        self.boss_x += self.boss_vx * FIXED_DT;
        self.boss_z += self.boss_vz * FIXED_DT;

        // Deterministic attract-mode player strafe
        let phase = f64::from(self.tick) * FIXED_DT;
        self.player_x = -6.5 + 2.0 * phase.cos();
        self.player_z = 5.0 * phase.sin();

        // Elastic duel projectile update with speed renormalization
        self.ball_x += self.ball_vx * FIXED_DT;
        self.ball_z += self.ball_vz * FIXED_DT;
        let wall_lim = ARENA_HALF - BALL_RADIUS;
        if self.mutant != Mutant::DisableBounds {
            if self.ball_x > wall_lim || self.ball_x < -wall_lim {
                self.ball_x = self.ball_x.clamp(-wall_lim, wall_lim);
                self.ball_vx = -self.ball_vx;
            }
            if self.ball_z > wall_lim || self.ball_z < -wall_lim {
                self.ball_z = self.ball_z.clamp(-wall_lim, wall_lim);
                self.ball_vz = -self.ball_vz;
            }
            (self.player_x, self.player_z) =
                Self::clamp_box(self.player_x, self.player_z, PLAYER_RADIUS);
            (self.boss_x, self.boss_z) = Self::clamp_box(self.boss_x, self.boss_z, BOSS_RADIUS);
        }

        if self.mutant != Mutant::DisablePillarPushout {
            Self::push_out_pillars(&mut self.player_x, &mut self.player_z, PLAYER_RADIUS);
            Self::push_out_pillars(&mut self.boss_x, &mut self.boss_z, BOSS_RADIUS);
            Self::push_out_pillars(&mut self.ball_x, &mut self.ball_z, BALL_RADIUS);
        }

        if self.mutant == Mutant::SurgeEnergy {
            self.ball_vx *= 1.5;
            self.ball_vz *= 1.5;
        } else {
            let bspd = self.ball_vx.hypot(self.ball_vz).max(1e-9);
            let scale = BALL_SPEED_V0 / bspd;
            self.ball_vx *= scale;
            self.ball_vz *= scale;
        }

        if self.tick % 120 == 0 && self.relics_active > 0 {
            self.relics_active -= 1;
            if self.mutant != Mutant::DropRelicCounter {
                self.relics_collected += 1;
            }
        }
        if self.tick >= MAX_TICKS && self.state == EpisodeState::Playing {
            self.state = EpisodeState::BoundedTimeout;
        }
    }

    /// Evaluate all 5 provable game studio contracts on the current frame.
    #[must_use]
    pub fn evaluate_gates(&self) -> GateReport {
        let in_box = |x: f64, z: f64, r: f64| {
            let lim = ARENA_HALF - r + 1e-5;
            x.abs() <= lim && z.abs() <= lim
        };
        let bounds_ok = in_box(self.player_x, self.player_z, PLAYER_RADIUS)
            && in_box(self.boss_x, self.boss_z, BOSS_RADIUS)
            && in_box(self.ball_x, self.ball_z, BALL_RADIUS);

        let ball_spd = self.ball_vx.hypot(self.ball_vz);
        let boss_spd = self.boss_vx.hypot(self.boss_vz);
        let energy_ok =
            (ball_spd - BALL_SPEED_V0).abs() < 1e-5 && boss_spd <= BOSS_MAX_SPEED + 1e-5;

        let pillar_ok = PILLARS.iter().all(|&(px, pz)| {
            (self.player_x - px).hypot(self.player_z - pz) >= PLAYER_RADIUS + PILLAR_RADIUS - 1e-5
                && (self.boss_x - px).hypot(self.boss_z - pz) >= BOSS_RADIUS + PILLAR_RADIUS - 1e-5
                && (self.ball_x - px).hypot(self.ball_z - pz) >= BALL_RADIUS + PILLAR_RADIUS - 1e-5
        });

        let los_ok = !self.los_violated;
        let relics_conserved =
            self.relics_active.saturating_add(self.relics_collected) == RELIC_TOTAL;
        let bounded_ticks = self.tick <= MAX_TICKS;
        let state_valid = self.tick < MAX_TICKS || self.state != EpisodeState::Playing;
        let termination_ok = relics_conserved && bounded_ticks && state_valid;

        GateReport {
            bounds_ok,
            energy_ok,
            pillar_ok,
            los_ok,
            termination_ok,
        }
    }
}

/// Canonical `pv` `kind: simulation` YAML emitted by the Game Studio.
#[must_use]
pub fn studio_pv_contract_yaml() -> &'static str {
    r#"metadata:
  version: "1.0.0"
  kind: pattern
  description: "Verified Game Studio .apr PolicyMlp + fixed-timestep arena contract"
  references:
    - "Meyer (1992) IEEE Computer Design by Contract"
shape:
  targetClass: "gstudio:ArenaSession"
  closed: true
  ignoredProperties:
    - "rdf:type"
  properties:
    - {path: "gstudio:seed", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
    - {path: "gstudio:maxTicks", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^([1-9]|[1-9][0-9]|[1-8][0-9]{2}|900)$"}
equations:
  studio_bounds:
    formula: "abs(x) <= R - r && abs(z) <= R - r"
    domain: "entities ∈ {Player, Boss, Ball}"
    codomain: "bool"
  studio_energy:
    formula: "abs(||v_ball|| - v0) < 1e-5 && ||v_boss|| <= v_max"
    domain: "velocities"
    codomain: "bool"
  studio_termination:
    formula: "relics_active + relics_collected == 3 && tick <= MAX_TICKS"
    domain: "ArenaSim"
    codomain: "bool"
proof_obligations:
  - type: invariant
    property: "Arena bounds and pillar exclusion hold at every fixed step"
    formal: "bounds_ok(sim) && pillar_ok(sim)"
    tolerance: 1.0e-5
    applies_to: studio_bounds
  - type: conservation
    property: "Elastic projectile kinetic speed is conserved"
    formal: "abs(||v_ball|| - v0) < 1e-5"
    tolerance: 1.0e-5
    applies_to: studio_energy
  - type: termination
    property: "Relics conserve and episode terminates within MAX_TICKS"
    formal: "tick <= MAX_TICKS && relics_active + relics_collected == 3"
    tolerance: 0.0
    applies_to: studio_termination
falsification_tests:
  - id: FALSIFY-STUDIO-001
    rule: "Bounds and pillar mutants fail"
    prediction: "Mutants DisableBounds and DisablePillarPushout fail evaluate_gates()"
    test: "cargo test --example wasm_verified_game_studio -- mutants"
    if_fails: "Gate did not detect spatial or pillar violation"
  - id: FALSIFY-STUDIO-002
    rule: "Energy, LOS, and relic mutants fail"
    prediction: "Mutants SurgeEnergy, BypassLosOcclusion, and DropRelicCounter fail"
    test: "cargo test --example wasm_verified_game_studio -- mutants"
    if_fails: "Gate missed energy surge, pierced pillar, or leaked relic"
"#
}

/// Pure-Rust SHA-256 hex digest helper.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn main() -> Result<()> {
    let mut ctx = RecipeContext::new("wasm_verified_game_studio")?;
    let signing_key = [0x42_u8; 32];
    let trusted_pubkey = SigningKey::from_bytes(&signing_key)
        .verifying_key()
        .to_bytes();
    let policy = PolicyMlp::preset_opponent(202_691);
    let apr_bytes = policy.encode_signed_apr(&signing_key);
    let apr_sha = sha256_hex(&apr_bytes);

    let apr_path = ctx.path("opponent_policy.apr");
    fs::write(&apr_path, &apr_bytes)?;
    let loaded =
        PolicyMlp::decode_verified_apr(&fs::read(&apr_path)?, Some(&apr_sha), &trusted_pubkey)?;

    let contract = parse_contract_str(studio_pv_contract_yaml())
        .map_err(|e| CookbookError::invalid_format(format!("studio contract parse: {e}")))?;
    let violations = validate_contract(&contract);
    if !violations.is_empty() {
        return Err(CookbookError::invalid_format(format!(
            "studio contract failed with {} violation(s)",
            violations.len()
        )));
    }

    let mut sim = ArenaSim::new(202_691);
    for _ in 0..300 {
        sim.step(&loaded);
        if sim.state == EpisodeState::Playing && sim.tick % 45 == 0 {
            sim.fire_sunlight_beam();
        }
        let gates = sim.evaluate_gates();
        if !gates.all_pass() {
            return Err(CookbookError::invalid_format(format!(
                "contract violation at tick {}: {:?}",
                sim.tick, gates
            )));
        }
    }

    ctx.record_metric("apr_bytes", apr_bytes.len() as i64);
    ctx.record_metric("ticks_verified", i64::from(sim.tick));
    ctx.record_string_metric("apr_sha256", &apr_sha);
    println!(
        "Game Studio .apr policy: {} B (sha256:{})",
        apr_bytes.len(),
        &apr_sha[..16]
    );
    println!(
        "Verified {} deterministic 60Hz ticks: 5/5 gates PASS",
        sim.tick
    );
    ctx.report()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_runs_and_apr_tamper_fails_closed() {
        main().expect("wasm_verified_game_studio main succeeds");
        let key = [0x11_u8; 32];
        let trusted_pub = SigningKey::from_bytes(&key).verifying_key().to_bytes();
        let p = PolicyMlp::preset_opponent(99);
        let bytes = p.encode_signed_apr(&key);
        let sha = sha256_hex(&bytes);
        let decoded =
            PolicyMlp::decode_verified_apr(&bytes, Some(&sha), &trusted_pub).expect("decode");
        assert_eq!(p, decoded);

        let mut bad_payload = bytes.clone();
        let last = bad_payload.len() - 1;
        bad_payload[last] ^= 0xff;
        assert!(PolicyMlp::decode_verified_apr(&bad_payload, Some(&sha), &trusted_pub).is_err());
        assert!(PolicyMlp::decode_verified_apr(&bad_payload, None, &trusted_pub).is_err());

        let mut bad_hdr = bytes;
        bad_hdr[7] = 3; // Int4 quantization instead of FP32
        assert!(PolicyMlp::decode_verified_apr(&bad_hdr, None, &trusted_pub).is_err());

        let attacker_key = [0x99_u8; 32];
        let attacker_apr = p.encode_signed_apr(&attacker_key);
        assert!(PolicyMlp::decode_verified_apr(&attacker_apr, None, &trusted_pub).is_err());

        assert_eq!(
            ArenaSim::ray_circle_t(4.5, 4.5, 1.0, 0.0, 4.5, 4.5, 0.9),
            Some(0.0)
        );
    }

    #[test]
    fn break_it_mutants_trip_every_single_gate() {
        let policy = PolicyMlp::preset_opponent(202_691);

        // 1. Bounds mutant
        let mut s_bounds = ArenaSim::new(45);
        s_bounds.mutant = Mutant::DisableBounds;
        for _ in 0..400 {
            s_bounds.step(&policy);
        }
        assert!(!s_bounds.evaluate_gates().bounds_ok);

        // 2. Energy surge mutant
        let mut s_energy = ArenaSim::new(45);
        s_energy.mutant = Mutant::SurgeEnergy;
        s_energy.step(&policy);
        assert!(!s_energy.evaluate_gates().energy_ok);

        // 3. Pillar penetration mutant
        let mut s_pillar = ArenaSim::new(45);
        s_pillar.mutant = Mutant::DisablePillarPushout;
        s_pillar.ball_x = 4.5;
        s_pillar.ball_z = 4.5;
        s_pillar.step(&policy);
        assert!(!s_pillar.evaluate_gates().pillar_ok);

        // 4. Ray-cylinder LOS occlusion mutant
        let mut s_los = ArenaSim::new(45);
        s_los.player_x = -7.5;
        s_los.player_z = -7.5;
        s_los.boss_x = -1.0;
        s_los.boss_z = -1.0;
        assert!(!s_los.fire_sunlight_beam()); // blocked by (-4.5, -4.5) pillar
        s_los.mutant = Mutant::BypassLosOcclusion;
        assert!(s_los.fire_sunlight_beam());
        assert!(!s_los.evaluate_gates().los_ok);

        // 5. Relic conservation mutant
        let mut s_relic = ArenaSim::new(45);
        s_relic.mutant = Mutant::DropRelicCounter;
        for _ in 0..120 {
            s_relic.step(&policy);
        }
        assert!(!s_relic.evaluate_gates().termination_ok);
    }

    #[test]
    fn episode_terminates_within_max_ticks_and_pv_contract_validates() {
        let policy = PolicyMlp::preset_opponent(77);
        let mut sim = ArenaSim::new(77);
        for _ in 0..=MAX_TICKS {
            sim.step(&policy);
        }
        assert_ne!(sim.state, EpisodeState::Playing);
        assert_eq!(sim.tick, MAX_TICKS);
        assert!(sim.evaluate_gates().all_pass());

        let c = parse_contract_str(studio_pv_contract_yaml()).expect("parse");
        assert!(validate_contract(&c).is_empty());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(100))]

        #[test]
        fn prop_all_contracts_hold_across_seeds(seed in 1u64..100_000) {
            let policy = PolicyMlp::preset_opponent(seed);
            let mut s1 = ArenaSim::new(seed);
            let mut s2 = ArenaSim::new(seed);
            for _ in 0..150 {
                s1.step(&policy);
                s2.step(&policy);
                if s1.tick % 50 == 0 {
                    s1.fire_sunlight_beam();
                    s2.fire_sunlight_beam();
                }
                prop_assert!(s1.evaluate_gates().all_pass());
            }
            prop_assert!((s1.boss_x - s2.boss_x).abs() < 1e-12);
            prop_assert!((s1.ball_x - s2.ball_x).abs() < 1e-12);
        }
    }
}
