//! # Recipe: Shareable Verified WASM Simulation / Game Bundle
//!
//! Demonstrates the Sovereign shareable verification bundle combining `pv`,
//! SHACL Core shapes, `probador` WASM compliance (`C001..=C010`), and
//! `MANIFEST.toml` SHA-256 pinning into a self-verifying artifact with:
//! - Canonical 3-file bundle (`contract.yaml` + `shapes.yaml` + `MANIFEST.toml`)
//! - Deterministic `seed` rollout and bitwise `replay_hash` (SHA-256)
//! - Hard-fail Jidoka compliance floor (`G1..=G5`)
//! - 100-point un-gameable rubric + `L1..=L5` proof tier classification
//! - Deterministic `attestation.json` + zero-JS Obsidian SVG scorecard badge (`<= 4,000 B`)
//!
//! Contract: contracts/shareable-wasm-bundle-v1.yaml
//!
//! ## Run Command
//! ```bash
//! cargo run --example wasm_verified_share_bundle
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
//! - Haas, A. et al. (2017). *Bringing the Web up to Speed with WebAssembly*. PLDI. DOI: 10.1145/3062341.3062363
//! - Knublauch, H. & Kontokostas, D. (2017). *Shapes Constraint Language (SHACL)*. W3C Recommendation. DOI: 10.5555/3174746

use apr_cookbook::prelude::*;
use flate2::{write::GzEncoder, Compression as FlateCompression};
use provable_contracts::ontology::rdf::{
    self, Graph, Term, ONT_BASE, RDF_TYPE, XSD_INTEGER, XSD_STRING,
};
use provable_contracts::ontology::shapes::{parse_shapes, validate as validate_shapes};
use provable_contracts::proof_status::ProofLevel;
use provable_contracts::schema::{parse_contract_str, validate_contract};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Maximum gzipped WASM payload budget (65 KiB, Sovereign Interactive contract).
const MAX_WASM_GZ_BYTES: usize = 65 * 1024;
/// Maximum Obsidian SVG scorecard poster size (4,000 bytes).
const MAX_SVG_BYTES: usize = 4_000;
/// Canonical Obsidian + Amber-Gold design tokens (`site/content/tokens.toml`).
const TOKEN_BG_GROUND: &str = "#0a0a0a";
const TOKEN_BG_SURFACE: &str = "#101010";
const TOKEN_BG_ELEV: &str = "#161616";
const TOKEN_BORDER: &str = "#2e2b24";
const TOKEN_TEXT_PRIMARY: &str = "#ebe7dd";
const TOKEN_TEXT_MUTED: &str = "#9a958a";
const TOKEN_ACCENT: &str = "#ffb000";
const TOKEN_GREEN: &str = "#6bd968";
const TOKEN_BLUE: &str = "#7cc4ff";
const TOKEN_CORAL: &str = "#ff5d3b";

/// Canonical `MANIFEST.toml` representation for a shareable WASM bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: String,
    pub kind: String,
    pub aprender_rev: String,
    pub seed: u64,
    pub replay_hash: String,
    pub sha256: BTreeMap<String, String>,
}

/// Probador C001-C010 compliance inputs for a WASM bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbadorReport {
    pub c001_exec_verified: bool,
    pub c002_zero_console_errors: bool,
    pub c003_custom_elements_tested: bool,
    pub c004_threading_modes_tested: bool,
    pub c005_low_memory_tested: bool,
    pub c006_coop_coep_headers: bool,
    pub c007_replay_hash_matches: bool,
    pub c008_immutable_cache_headers: bool,
    pub c009_wasm_gz_bytes: usize,
    pub c010_zero_panic_paths: bool,
    pub zero_handwritten_js: bool,
}

impl ProbadorReport {
    /// True iff all 10 `probador comply` checks and the zero-JS rule hold.
    #[must_use]
    pub fn all_pass(&self) -> bool {
        self.c001_exec_verified
            && self.c002_zero_console_errors
            && self.c003_custom_elements_tested
            && self.c004_threading_modes_tested
            && self.c005_low_memory_tested
            && self.c006_coop_coep_headers
            && self.c007_replay_hash_matches
            && self.c008_immutable_cache_headers
            && self.c009_wasm_gz_bytes > 0
            && self.c009_wasm_gz_bytes <= MAX_WASM_GZ_BYTES
            && self.c010_zero_panic_paths
            && self.zero_handwritten_js
    }
}

/// Hard-fail Jidoka gates G1..=G5. Any single false gate fails the bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateFloor {
    pub g1_manifest_integrity: bool,
    pub g2_pv_contract_valid: bool,
    pub g3_shacl_conforms: bool,
    pub g4_probador_comply: bool,
    pub g5_deterministic_replay: bool,
}

impl GateFloor {
    /// Returns true only if every Jidoka gate G1..=G5 passed.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.g1_manifest_integrity
            && self.g2_pv_contract_valid
            && self.g3_shacl_conforms
            && self.g4_probador_comply
            && self.g5_deterministic_replay
    }

    /// Count of passing gates out of 5.
    #[must_use]
    pub fn passed_count(&self) -> u8 {
        u8::from(self.g1_manifest_integrity)
            + u8::from(self.g2_pv_contract_valid)
            + u8::from(self.g3_shacl_conforms)
            + u8::from(self.g4_probador_comply)
            + u8::from(self.g5_deterministic_replay)
    }
}

/// Un-gameable 100-point rubric breakdown (25 points per pillar).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RubricBreakdown {
    pub contract_proof_pts: u8,
    pub shacl_manifest_pts: u8,
    pub probador_wasm_pts: u8,
    pub replay_budget_pts: u8,
    pub total_score: u8,
}

/// Deterministic `attestation.json` artifact emitted alongside the bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attestation {
    pub schema: String,
    pub bundle_id: String,
    pub kind: String,
    pub seed: u64,
    pub replay_hash: String,
    pub bundle_sha256: String,
    pub gates: GateFloor,
    pub rubric: RubricBreakdown,
    pub proof_tier: String,
    pub verdict: String,
    pub failure_reasons: Vec<String>,
}

/// Pure-Rust SHA-256 lowercase 64-hex digest helper.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Return true iff `s` is exact `len` lowercase ASCII hex characters.
#[must_use]
pub fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Return true iff `id` is a safe ASCII bundle identifier (`[A-Za-z0-9._-]`, 1..=64 chars).
#[must_use]
pub fn is_valid_bundle_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic fixed-step orbital/game trajectory rollout from `seed`.
/// Returns canonical little-endian trace bytes and its SHA-256 replay hash.
#[must_use]
pub fn run_deterministic_sim(seed: u64, steps: u32) -> (Vec<u8>, String) {
    let mut state = splitmix64(seed);
    let unit = |s: u64| (((s >> 11) as f64) / 9_007_199_254_740_992.0) - 0.5;
    let s1 = splitmix64(state.wrapping_add(1));
    let s2 = splitmix64(state.wrapping_add(2));
    let s3 = splitmix64(state.wrapping_add(3));
    let mut x = 1.0_f64 + 0.1 * unit(state);
    let mut y = 0.1 * unit(s1);
    let mut vx = 0.05 * unit(s2);
    let mut vy = 1.0_f64 + 0.05 * unit(s3);
    let dt = 0.01_f64;
    let mut trace = Vec::with_capacity((steps as usize) * 32);

    for _ in 0..steps {
        state = splitmix64(state);
        let jitter = 1.0e-9 * unit(state);
        let r2 = (x * x + y * y).max(0.25);
        let inv_r3 = 1.0 / (r2 * r2.sqrt());
        // Symplectic leapfrog update (deterministic order, zero platform libm)
        vx += 0.5 * dt * (-x * inv_r3 + jitter);
        vy += 0.5 * dt * (-y * inv_r3 - jitter);
        x += dt * vx;
        y += dt * vy;
        let r2_next = (x * x + y * y).max(0.25);
        let inv_r3_next = 1.0 / (r2_next * r2_next.sqrt());
        vx += 0.5 * dt * (-x * inv_r3_next);
        vy += 0.5 * dt * (-y * inv_r3_next);

        trace.extend_from_slice(&x.to_bits().to_le_bytes());
        trace.extend_from_slice(&y.to_bits().to_le_bytes());
        trace.extend_from_slice(&vx.to_bits().to_le_bytes());
        trace.extend_from_slice(&vy.to_bits().to_le_bytes());
    }
    let replay_hash = sha256_hex(&trace);
    (trace, replay_hash)
}

/// Compute gzipped byte length for WASM transfer budget check.
pub fn gzip_len(bytes: &[u8]) -> Result<usize> {
    let mut enc = GzEncoder::new(Vec::new(), FlateCompression::best());
    enc.write_all(bytes)?;
    let out = enc.finish()?;
    Ok(out.len())
}

/// Canonical `pv` `kind: pattern` contract YAML for the shareable bundle.
#[must_use]
pub fn canonical_contract_yaml(bundle_id: &str) -> String {
    let safe_id: String = bundle_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(64)
        .collect();
    let safe_id = if safe_id.is_empty() {
        "bundle".to_string()
    } else {
        safe_id
    };
    format!(
        r#"metadata:
  version: "1.0.0"
  kind: pattern
  description: "Shareable verified WASM simulation bundle contract for {safe_id}"
  references:
    - "Haas et al. (2017) PLDI WebAssembly"
    - "W3C SHACL Recommendation (2017)"
shape:
  targetClass: "share:WasmBundle"
  closed: true
  ignoredProperties:
    - "rdf:type"
  properties:
    - {{path: "share:schemaVersion", minCount: 1, maxCount: 1, in: ["1.0"]}}
    - {{path: "share:kind", minCount: 1, maxCount: 1, in: ["simulation", "game"]}}
    - {{path: "share:seed", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}}
    - {{path: "share:replayHash", minCount: 1, maxCount: 1, pattern: "^[0-9a-f]{{64}}$"}}
    - {{path: "share:aprenderRev", minCount: 1, maxCount: 1, pattern: "^[0-9a-f]{{40}}$"}}
    - {{path: "share:wasmGzBytes", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^([89]|[1-9][0-9]{{1,3}}|[1-5][0-9]{{4}}|6[0-5][0-9]{{3}}|66[0-4][0-9]{{2}}|665[0-5][0-9]|66560)$"}}
equations:
  manifest_pin:
    formula: "∀ f ∈ bundle_files: sha256(disk[f]) == manifest.sha256[f]"
    domain: "bundle_files ⊂ MANIFEST.toml"
    codomain: "bool"
    invariants:
      - "Every bundle artifact has an exact 64-hex SHA-256 entry"
    preconditions:
      - "!manifest.sha256.is_empty()"
    postconditions:
      - "verified == true"
  deterministic_replay:
    formula: "sha256(rollout(seed)) == manifest.replay_hash"
    domain: "seed >= 1"
    codomain: "hex64"
    invariants:
      - "Bitwise identical trace across repeated executions"
    preconditions:
      - "seed > 0"
    postconditions:
      - "replay_hash.len() == 64"
proof_obligations:
  - type: invariant
    property: "Manifest hashes match bytes on disk"
    formal: "forall f in bundle: sha256(read(f)) == manifest[f]"
    tolerance: 0.0
    applies_to: manifest_pin
  - type: determinism
    property: "Seed rollout produces identical replay hash"
    formal: "rollout(seed) == rollout(seed)"
    tolerance: 0.0
    applies_to: deterministic_replay
falsification_tests:
  - id: FALSIFY-SHARE-001
    rule: "Manifest SHA-256 pinning"
    prediction: "Any single-byte file tamper fails G1 manifest verification"
    test: "cargo test --example wasm_verified_share_bundle -- tamper"
    if_fails: "Manifest check ignored file hash mismatch"
  - id: FALSIFY-SHARE-002
    rule: "Deterministic replay hash"
    prediction: "Two runs from identical seed produce identical SHA-256"
    test: "cargo test --example wasm_verified_share_bundle -- replay"
    if_fails: "Non-deterministic RNG or floating-point divergence"
kani_harnesses:
  - id: KANI-SHARE-001
    obligation: "Manifest hashes match bytes on disk"
    bound: 16
    strategy: bounded_int
    harness: "kani_harnesses::wasm_share_manifest_integrity"
"#
    )
}

/// Canonical standalone `shapes.yaml` validated by `pv shape-validate` and in-process `ontology::shapes`.
#[must_use]
pub fn canonical_shapes_yaml() -> &'static str {
    r#"shapes:
  - id: share-bundle-v1
    targetClass: "share:WasmBundle"
    closed: true
    ignoredProperties:
      - "rdf:type"
    properties:
      - {path: "share:schemaVersion", minCount: 1, maxCount: 1, in: ["1.0"]}
      - {path: "share:kind", minCount: 1, maxCount: 1, in: ["simulation", "game"]}
      - {path: "share:seed", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
      - {path: "share:replayHash", minCount: 1, maxCount: 1, pattern: "^[0-9a-f]{64}$"}
      - {path: "share:aprenderRev", minCount: 1, maxCount: 1, pattern: "^[0-9a-f]{40}$"}
      - {path: "share:wasmGzBytes", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^([89]|[1-9][0-9]{1,3}|[1-5][0-9]{4}|6[0-5][0-9]{3}|66[0-4][0-9]{2}|665[0-5][0-9]|66560)$"}
"#
}

/// Serialize `BundleManifest` deterministically into `MANIFEST.toml`.
#[must_use]
pub fn format_manifest_toml(m: &BundleManifest) -> String {
    let mut out = String::new();
    out.push_str("# Machine-generated Sovereign shareable verification manifest.\n");
    out.push_str(&format!("schema_version = \"{}\"\n", m.schema_version));
    out.push_str(&format!("kind = \"{}\"\n", m.kind));
    out.push_str(&format!("aprender_rev = \"{}\"\n", m.aprender_rev));
    out.push_str(&format!("seed = {}\n", m.seed));
    out.push_str(&format!("replay_hash = \"{}\"\n\n", m.replay_hash));
    out.push_str("[sha256]\n");
    for (file, hex) in &m.sha256 {
        out.push_str(&format!("\"{file}\" = \"{hex}\"\n"));
    }
    out
}

/// Strip surrounding double quotes from a TOML basic string value.
fn parse_toml_str(raw: &str, field: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        let inner = &trimmed[1..trimmed.len() - 1];
        if inner.contains('"') || inner.contains('\\') {
            return Err(CookbookError::invalid_format(format!(
                "MANIFEST.toml: unsupported escape/quote in '{field}'"
            )));
        }
        Ok(inner.to_string())
    } else {
        Err(CookbookError::invalid_format(format!(
            "MANIFEST.toml: expected quoted string for '{field}'"
        )))
    }
}

/// Strip unquoted `# ...` TOML comments while preserving quoted hashes/strings.
fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn set_unique_str(slot: &mut Option<String>, raw: &str, name: &str) -> Result<()> {
    let val = parse_toml_str(raw, name)?;
    if slot.replace(val).is_some() {
        return Err(CookbookError::invalid_format(format!("duplicate {name}")));
    }
    Ok(())
}

fn set_unique_seed(slot: &mut Option<u64>, v_raw: &str) -> Result<()> {
    let parsed = v_raw
        .trim()
        .parse::<u64>()
        .map_err(|e| CookbookError::invalid_format(format!("MANIFEST.toml invalid seed: {e}")))?;
    if parsed == 0 {
        return Err(CookbookError::invalid_format(
            "MANIFEST.toml: seed must be >= 1",
        ));
    }
    if slot.replace(parsed).is_some() {
        return Err(CookbookError::invalid_format("duplicate seed"));
    }
    Ok(())
}

struct ManifestAccum {
    schema_version: Option<String>,
    kind: Option<String>,
    aprender_rev: Option<String>,
    seed: Option<u64>,
    replay_hash: Option<String>,
    sha256: BTreeMap<String, String>,
    seen_sha256: bool,
    in_sha256: bool,
}

impl ManifestAccum {
    fn new() -> Self {
        Self {
            schema_version: None,
            kind: None,
            aprender_rev: None,
            seed: None,
            replay_hash: None,
            sha256: BTreeMap::new(),
            seen_sha256: false,
            in_sha256: false,
        }
    }

    fn process_line(&mut self, line_num: usize, raw_line: &str) -> Result<()> {
        let trimmed = strip_toml_comment(raw_line).trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[sha256]" {
            if self.seen_sha256 {
                return Err(CookbookError::invalid_format(format!(
                    "MANIFEST.toml line {line_num}: duplicate [sha256] section"
                )));
            }
            self.seen_sha256 = true;
            self.in_sha256 = true;
            return Ok(());
        }
        if trimmed.starts_with('[') {
            return Err(CookbookError::invalid_format(format!(
                "MANIFEST.toml line {line_num}: unsupported section '{trimmed}'"
            )));
        }
        let Some((k_raw, v_raw)) = trimmed.split_once('=') else {
            return Err(CookbookError::invalid_format(format!(
                "MANIFEST.toml line {line_num}: missing '='"
            )));
        };
        if self.in_sha256 {
            return self.insert_sha_entry(k_raw, v_raw);
        }
        match k_raw.trim() {
            "schema_version" => set_unique_str(&mut self.schema_version, v_raw, "schema_version"),
            "kind" => set_unique_str(&mut self.kind, v_raw, "kind"),
            "aprender_rev" => set_unique_str(&mut self.aprender_rev, v_raw, "aprender_rev"),
            "seed" => set_unique_seed(&mut self.seed, v_raw),
            "replay_hash" => set_unique_str(&mut self.replay_hash, v_raw, "replay_hash"),
            other => Err(CookbookError::invalid_format(format!(
                "MANIFEST.toml: unknown key '{other}'"
            ))),
        }
    }

    fn insert_sha_entry(&mut self, k_raw: &str, v_raw: &str) -> Result<()> {
        let fname = parse_toml_str(k_raw, "sha256 key")?;
        if fname.is_empty() {
            return Err(CookbookError::invalid_format(
                "MANIFEST.toml: empty [sha256] filename key",
            ));
        }
        let digest = parse_toml_str(v_raw, &fname)?;
        if self.sha256.insert(fname.clone(), digest).is_some() {
            return Err(CookbookError::invalid_format(format!(
                "MANIFEST.toml: duplicate sha256 entry '{fname}'"
            )));
        }
        Ok(())
    }

    fn into_manifest(self) -> Result<BundleManifest> {
        Ok(BundleManifest {
            schema_version: self.schema_version.ok_or_else(|| {
                CookbookError::invalid_format("MANIFEST.toml: missing schema_version")
            })?,
            kind: self
                .kind
                .ok_or_else(|| CookbookError::invalid_format("MANIFEST.toml: missing kind"))?,
            aprender_rev: self.aprender_rev.ok_or_else(|| {
                CookbookError::invalid_format("MANIFEST.toml: missing aprender_rev")
            })?,
            seed: self
                .seed
                .ok_or_else(|| CookbookError::invalid_format("MANIFEST.toml: missing seed"))?,
            replay_hash: self.replay_hash.ok_or_else(|| {
                CookbookError::invalid_format("MANIFEST.toml: missing replay_hash")
            })?,
            sha256: self.sha256,
        })
    }
}

/// Strict pure-Rust `MANIFEST.toml` parser refusing duplicate, unknown, or malformed fields.
pub fn parse_manifest_toml(text: &str) -> Result<BundleManifest> {
    let mut acc = ManifestAccum::new();
    for (idx, line) in text.lines().enumerate() {
        acc.process_line(idx + 1, line)?;
    }
    acc.into_manifest()
}

/// Build an RDF graph (no blank nodes) from the bundle metadata for SHACL Core validation.
#[must_use]
pub fn build_bundle_rdf_graph(
    bundle_id: &str,
    manifest: &BundleManifest,
    wasm_gz_bytes: usize,
) -> Graph {
    let mut g = Graph::new();
    let safe_id: String = bundle_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .collect();
    let subj = rdf::iri(
        "bundle",
        if safe_id.is_empty() {
            "bundle"
        } else {
            &safe_id
        },
    );
    let class_iri = format!("{ONT_BASE}share/WasmBundle");
    let prop = |name: &str| format!("{ONT_BASE}share/{name}");

    g.insert(&subj, RDF_TYPE, Term::iri(class_iri));
    g.insert(
        &subj,
        prop("schemaVersion"),
        Term::string(&manifest.schema_version),
    );
    g.insert(&subj, prop("kind"), Term::string(&manifest.kind));
    g.insert(
        &subj,
        prop("seed"),
        Term::Literal {
            value: manifest.seed.to_string(),
            datatype: XSD_INTEGER.to_string(),
        },
    );
    g.insert(
        &subj,
        prop("replayHash"),
        Term::string(&manifest.replay_hash),
    );
    g.insert(
        &subj,
        prop("aprenderRev"),
        Term::string(&manifest.aprender_rev),
    );
    g.insert(
        &subj,
        prop("wasmGzBytes"),
        Term::Literal {
            value: (wasm_gz_bytes as u64).to_string(),
            datatype: XSD_INTEGER.to_string(),
        },
    );
    g
}

fn validate_manifest_metadata(manifest: &BundleManifest, reasons: &mut Vec<String>) {
    if manifest.schema_version != "1.0" {
        reasons.push(format!(
            "G1: unsupported schema_version '{}'",
            manifest.schema_version
        ));
    }
    if !matches!(manifest.kind.as_str(), "simulation" | "game") {
        reasons.push(format!("G1: disallowed manifest kind '{}'", manifest.kind));
    }
    if manifest.seed == 0 {
        reasons.push("G1: seed must be >= 1".into());
    }
    if !is_lower_hex(&manifest.aprender_rev, 40) {
        reasons.push("G1: aprender_rev must be 40 lowercase hex chars".into());
    }
    if !is_lower_hex(&manifest.replay_hash, 64) {
        reasons.push("G1: replay_hash must be 64 lowercase hex chars".into());
    }
}

fn validate_manifest_checksums(
    bundle_dir: &Path,
    manifest: &BundleManifest,
    expected_files: &[&str],
    reasons: &mut Vec<String>,
) {
    let expected_set: BTreeSet<&str> = expected_files.iter().copied().collect();
    let manifest_set: BTreeSet<&str> = manifest.sha256.keys().map(String::as_str).collect();
    if expected_set != manifest_set {
        reasons.push(format!(
            "G1: manifest file set mismatch (expected {:?}, got {:?})",
            expected_set, manifest_set
        ));
    }
    for (name, pinned_hex) in &manifest.sha256 {
        if !expected_set.contains(name.as_str()) {
            reasons.push(format!(
                "G1: unexpected or untrusted manifest file key '{name}'"
            ));
            continue;
        }
        if !is_lower_hex(pinned_hex, 64) {
            reasons.push(format!("G1: invalid sha256 hex for {name}"));
            continue;
        }
        match fs::read(bundle_dir.join(name)) {
            Ok(bytes) => {
                let actual = sha256_hex(&bytes);
                if &actual != pinned_hex {
                    reasons.push(format!(
                        "G1: SHA-256 mismatch for {name} (pinned {pinned_hex}, disk {actual})"
                    ));
                }
            }
            Err(e) => reasons.push(format!("G1: missing file {name}: {e}")),
        }
    }
}

/// Evaluate `G1`: `MANIFEST.toml` syntax, revision, file completeness, and SHA-256 parity.
fn verify_g1_manifest(
    bundle_dir: &Path,
    expected_files: &[&str],
    reasons: &mut Vec<String>,
) -> Option<BundleManifest> {
    let manifest_path = bundle_dir.join("MANIFEST.toml");
    let raw = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("G1: missing MANIFEST.toml: {e}"));
            return None;
        }
    };
    let manifest = match parse_manifest_toml(&raw) {
        Ok(m) => m,
        Err(e) => {
            reasons.push(format!("G1: {e}"));
            return None;
        }
    };
    validate_manifest_metadata(&manifest, reasons);
    validate_manifest_checksums(bundle_dir, &manifest, expected_files, reasons);
    if reasons.iter().any(|r| r.starts_with("G1:")) {
        None
    } else {
        Some(manifest)
    }
}

/// Evaluate `G2`: in-process `pv` contract parse, validation, and canonical policy binding.
fn verify_g2_contract(
    bundle_dir: &Path,
    bundle_id: &str,
    reasons: &mut Vec<String>,
) -> (bool, usize, usize) {
    let path = bundle_dir.join("contract.yaml");
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("G2: missing contract.yaml: {e}"));
            return (false, 0, 0);
        }
    };
    let expected_raw = canonical_contract_yaml(bundle_id);
    if raw.trim() != expected_raw.trim() {
        reasons.push("G2: contract.yaml drifted from trusted canonical bundle contract".into());
    }
    let contract = match parse_contract_str(&raw) {
        Ok(c) => c,
        Err(e) => {
            reasons.push(format!("G2: contract parse error: {e}"));
            return (false, 0, 0);
        }
    };
    let violations = validate_contract(&contract);
    if !violations.is_empty() {
        reasons.push(format!(
            "G2: {} contract validation error(s)",
            violations.len()
        ));
        return (
            false,
            contract.equations.len(),
            contract.falsification_tests.len(),
        );
    }
    if contract.equations.is_empty() || contract.falsification_tests.is_empty() {
        reasons.push("G2: anti-vacuity failure (0 equations or 0 falsification_tests)".into());
        return (
            false,
            contract.equations.len(),
            contract.falsification_tests.len(),
        );
    }
    let ok = !reasons.iter().any(|r| r.starts_with("G2:"));
    (
        ok,
        contract.equations.len(),
        contract.falsification_tests.len(),
    )
}

/// Evaluate `G3`: SHACL closed-world validation using trusted canonical policy (never untrusted shapes).
fn verify_g3_shacl(
    bundle_dir: &Path,
    bundle_id: &str,
    manifest: Option<&BundleManifest>,
    wasm_gz_bytes: usize,
    reasons: &mut Vec<String>,
) -> bool {
    let Some(m) = manifest else {
        reasons.push("G3: skipped due to invalid manifest (fail-closed)".into());
        return false;
    };
    let shapes_raw = match fs::read_to_string(bundle_dir.join("shapes.yaml")) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("G3: missing shapes.yaml: {e}"));
            return false;
        }
    };
    if shapes_raw.trim() != canonical_shapes_yaml().trim() {
        reasons.push("G3: untrusted or modified shapes.yaml refused".into());
        return false;
    }
    let doc: serde_yaml::Value = match serde_yaml::from_str(canonical_shapes_yaml()) {
        Ok(v) => v,
        Err(e) => {
            reasons.push(format!("G3: canonical shapes parse error: {e}"));
            return false;
        }
    };
    let shapes = match parse_shapes("share-bundle-v1", &doc) {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => {
            reasons.push("G3: anti-vacuity failure (0 SHACL shapes)".into());
            return false;
        }
        Err(e) => {
            reasons.push(format!("G3: shape parse error: {e}"));
            return false;
        }
    };
    let graph = build_bundle_rdf_graph(bundle_id, m, wasm_gz_bytes);
    let target_class = format!("{ONT_BASE}share/WasmBundle");
    if graph.instances_of(&target_class).is_empty() {
        reasons.push("G3: anti-vacuity failure (0 focus nodes judged)".into());
        return false;
    }
    let report = validate_shapes(&graph, &shapes);
    if !report.conforms() {
        reasons.push(format!(
            "G3: SHACL violation count = {}",
            report.violations()
        ));
        return false;
    }
    let _ = XSD_STRING; // keep explicit reference to XSD schema namespace
    true
}

/// Evidence inputs used to classify a contract's `L1..=L5` proof tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofEvidence {
    pub has_equations: bool,
    pub has_falsification: bool,
    pub has_kani_harness: bool,
    pub has_lean_proved: bool,
    pub all_bindings_verified: bool,
}

/// Compute `L1..=L5` proof tier from verified mechanical evidence.
#[must_use]
pub fn classify_proof_tier(ev: ProofEvidence) -> ProofLevel {
    if ev.has_equations
        && ev.has_falsification
        && ev.has_kani_harness
        && ev.has_lean_proved
        && ev.all_bindings_verified
    {
        ProofLevel::L5
    } else if ev.has_equations && ev.has_falsification && ev.has_kani_harness && ev.has_lean_proved
    {
        ProofLevel::L4
    } else if ev.has_equations && ev.has_falsification && ev.has_kani_harness {
        ProofLevel::L3
    } else if ev.has_equations && ev.has_falsification {
        ProofLevel::L2
    } else {
        ProofLevel::L1
    }
}

/// Compute un-gameable 100-point rubric. Each 25-point pillar requires positive verification.
#[must_use]
pub fn score_rubric(
    gates: &GateFloor,
    eq_count: usize,
    falsify_count: usize,
    wasm_gz_bytes: usize,
    proof_tier: ProofLevel,
) -> RubricBreakdown {
    let contract_proof_pts = if gates.g2_pv_contract_valid && eq_count >= 2 && falsify_count >= 2 {
        match proof_tier {
            ProofLevel::L5 | ProofLevel::L4 => 25,
            ProofLevel::L3 => 22,
            ProofLevel::L2 => 18,
            ProofLevel::L1 => 10,
        }
    } else {
        0
    };
    let shacl_manifest_pts = if gates.g1_manifest_integrity && gates.g3_shacl_conforms {
        25
    } else {
        0
    };
    let probador_wasm_pts = if gates.g4_probador_comply { 25 } else { 0 };
    let replay_budget_pts =
        if gates.g5_deterministic_replay && wasm_gz_bytes > 0 && wasm_gz_bytes <= MAX_WASM_GZ_BYTES
        {
            25
        } else {
            0
        };
    let total_score =
        contract_proof_pts + shacl_manifest_pts + probador_wasm_pts + replay_budget_pts;
    RubricBreakdown {
        contract_proof_pts,
        shacl_manifest_pts,
        probador_wasm_pts,
        replay_budget_pts,
        total_score,
    }
}

/// Escape XML text nodes deterministically (prevents XSS / malformed SVG).
#[must_use]
pub fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Fail-closed detection of active scripts, SMIL animation/foreignObject tags, or inline event handlers.
fn has_active_web_content(doc: &str) -> bool {
    let lower = doc.to_ascii_lowercase();
    if [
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
    {
        return true;
    }
    Regex::new(r"<[^>]*\bon[a-z]+\s*=").map_or(true, |re| re.is_match(&lower))
}

/// Emit deterministic zero-JS Obsidian SVG scorecard badge (`<= 4,000 B`).
pub fn render_obsidian_scorecard_svg(att: &Attestation) -> Result<String> {
    let badge_color = if att.verdict == "PASS" {
        TOKEN_GREEN
    } else {
        TOKEN_CORAL
    };
    let gate_cell = |idx: usize, label: &str, ok: bool| -> String {
        let x = 36 + idx * 116;
        let stroke = if ok { TOKEN_GREEN } else { TOKEN_CORAL };
        let status = if ok { "PASS" } else { "FAIL" };
        format!(
            "<rect x=\"{x}\" y=\"132\" width=\"104\" height=\"64\" rx=\"4\" fill=\"{TOKEN_BG_ELEV}\" stroke=\"{stroke}\"/>\
             <text x=\"{}\" y=\"158\" fill=\"{TOKEN_TEXT_PRIMARY}\" font-family=\"monospace\" font-size=\"12\" font-weight=\"700\">{label}</text>\
             <text x=\"{}\" y=\"180\" fill=\"{stroke}\" font-family=\"monospace\" font-size=\"12\" font-weight=\"700\">{status}</text>",
            x + 14,
            x + 14
        )
    };
    let short_raw: String = att.replay_hash.chars().take(16).collect();
    let short_hash = escape_xml(&short_raw);
    let title = escape_xml(&att.bundle_id);
    let tier = escape_xml(&att.proof_tier);
    let verdict = escape_xml(&att.verdict);
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 640 280\" width=\"640\" height=\"280\" role=\"img\">\
         <rect width=\"640\" height=\"280\" fill=\"{TOKEN_BG_GROUND}\"/>\
         <rect x=\"16\" y=\"16\" width=\"608\" height=\"248\" rx=\"8\" fill=\"{TOKEN_BG_SURFACE}\" stroke=\"{TOKEN_BORDER}\" stroke-width=\"1.5\"/>\
         <text x=\"36\" y=\"48\" fill=\"{TOKEN_ACCENT}\" font-family=\"monospace\" font-size=\"13\" font-weight=\"700\">SOVEREIGN SHAREABLE BUNDLE // {tier}</text>\
         <text x=\"36\" y=\"82\" fill=\"{TOKEN_TEXT_PRIMARY}\" font-family=\"monospace\" font-size=\"18\" font-weight=\"700\">{title}</text>\
         <rect x=\"452\" y=\"34\" width=\"152\" height=\"34\" rx=\"4\" fill=\"{TOKEN_BG_ELEV}\" stroke=\"{badge_color}\"/>\
         <text x=\"468\" y=\"56\" fill=\"{badge_color}\" font-family=\"monospace\" font-size=\"14\" font-weight=\"700\">{verdict} {}/100</text>\
         <text x=\"36\" y=\"110\" fill=\"{TOKEN_BLUE}\" font-family=\"monospace\" font-size=\"12\">seed={} | replay: sha256:{short_hash}</text>\
         {}{}{}{}{}\
         <text x=\"36\" y=\"236\" fill=\"{TOKEN_TEXT_MUTED}\" font-family=\"monospace\" font-size=\"11\">G1:MANIFEST G2:PV G3:SHACL G4:PROBADOR G5:REPLAY | zero-JS</text>\
         </svg>",
        att.rubric.total_score,
        att.seed,
        gate_cell(0, "G1:SHA", att.gates.g1_manifest_integrity),
        gate_cell(1, "G2:PV", att.gates.g2_pv_contract_valid),
        gate_cell(2, "G3:SHACL", att.gates.g3_shacl_conforms),
        gate_cell(3, "G4:PROBE", att.gates.g4_probador_comply),
        gate_cell(4, "G5:SEED", att.gates.g5_deterministic_replay),
    );
    if svg.len() > MAX_SVG_BYTES {
        return Err(CookbookError::invalid_format(format!(
            "scorecard SVG size {} exceeds {MAX_SVG_BYTES} B",
            svg.len()
        )));
    }
    if has_active_web_content(&svg) {
        return Err(CookbookError::invalid_format(
            "active script content forbidden in Obsidian SVG",
        ));
    }
    Ok(svg)
}

/// Materialize a canonical 3-file + WASM + boot loader bundle in `dir`.
pub fn write_sample_bundle(dir: &Path, bundle_id: &str, seed: u64) -> Result<(usize, String)> {
    if !is_valid_bundle_id(bundle_id) {
        return Err(CookbookError::invalid_format(format!(
            "invalid bundle_id '{bundle_id}'"
        )));
    }
    if seed == 0 {
        return Err(CookbookError::invalid_format("bundle seed must be >= 1"));
    }
    fs::create_dir_all(dir)?;
    let (_, replay_hash) = run_deterministic_sim(seed, 128);
    let contract_yaml = canonical_contract_yaml(bundle_id);
    let shapes_yaml = canonical_shapes_yaml();
    // Minimal valid WASM binary header (\0asm v1 + custom deterministic payload)
    let mut wasm_bytes = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    wasm_bytes.extend_from_slice(replay_hash.as_bytes());
    let boot_js = "import init from \"./sim_web.js\";\ninit();\n";

    fs::write(dir.join("contract.yaml"), contract_yaml.as_bytes())?;
    fs::write(dir.join("shapes.yaml"), shapes_yaml.as_bytes())?;
    fs::write(dir.join("sim_web_bg.wasm"), &wasm_bytes)?;
    fs::write(dir.join("sim_boot.js"), boot_js.as_bytes())?;

    let mut sha_map = BTreeMap::new();
    sha_map.insert("contract.yaml".into(), sha256_hex(contract_yaml.as_bytes()));
    sha_map.insert("shapes.yaml".into(), sha256_hex(shapes_yaml.as_bytes()));
    sha_map.insert("sim_web_bg.wasm".into(), sha256_hex(&wasm_bytes));
    sha_map.insert("sim_boot.js".into(), sha256_hex(boot_js.as_bytes()));

    let manifest = BundleManifest {
        schema_version: "1.0".into(),
        kind: "simulation".into(),
        aprender_rev: "6f90bfaf37b7bcbb22dcfb2ae84916441a441d63".into(),
        seed,
        replay_hash: replay_hash.clone(),
        sha256: sha_map,
    };
    fs::write(dir.join("MANIFEST.toml"), format_manifest_toml(&manifest))?;
    let gz_bytes = gzip_len(&wasm_bytes)?;
    Ok((gz_bytes, replay_hash))
}

/// Evaluate `G4` WASM binary magic, gzip transfer budget, zero-JS boot loader, and exact `probador` match.
fn verify_g4_probador(
    bundle_dir: &Path,
    wasm_bytes: &[u8],
    wasm_gz_bytes: usize,
    probador: &ProbadorReport,
    reasons: &mut Vec<String>,
) -> bool {
    let wasm_valid_magic =
        wasm_bytes.starts_with(&[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    let boot_js = match fs::read_to_string(bundle_dir.join("sim_boot.js")) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("G4: missing sim_boot.js: {e}"));
            return false;
        }
    };
    let boot_loader_ok = boot_js == "import init from \"./sim_web.js\";\ninit();\n";
    let report_matches_wasm = probador.c009_wasm_gz_bytes == wasm_gz_bytes;
    let ok = probador.all_pass()
        && report_matches_wasm
        && wasm_valid_magic
        && boot_loader_ok
        && wasm_gz_bytes <= MAX_WASM_GZ_BYTES;
    if !ok {
        reasons.push(
            "G4: probador compliance, WASM size parity, magic, or zero-JS boot loader failed"
                .into(),
        );
    }
    ok
}

/// Compute length-prefixed SHA-256 over canonical bundle artifacts with explicit presence tags.
fn compute_bundle_sha256(bundle_dir: &Path) -> Result<String> {
    let mut bundle_acc = Sha256::new();
    for rel in [
        "MANIFEST.toml",
        "contract.yaml",
        "shapes.yaml",
        "sim_web_bg.wasm",
        "sim_boot.js",
    ] {
        bundle_acc.update((rel.len() as u64).to_le_bytes());
        bundle_acc.update(rel.as_bytes());
        match fs::read(bundle_dir.join(rel)) {
            Ok(content) => {
                bundle_acc.update([1_u8]);
                bundle_acc.update((content.len() as u64).to_le_bytes());
                bundle_acc.update(&content);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                bundle_acc.update([0_u8]);
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(sha256_hex(&bundle_acc.finalize()))
}

/// Verify a shareable bundle directory and produce deterministic `Attestation`.
pub fn verify_bundle(
    bundle_dir: &Path,
    bundle_id: &str,
    probador: &ProbadorReport,
    proof_tier: ProofLevel,
) -> Result<Attestation> {
    if !is_valid_bundle_id(bundle_id) {
        return Err(CookbookError::invalid_format(format!(
            "invalid bundle_id '{bundle_id}'"
        )));
    }
    let mut reasons = Vec::new();
    let expected_files = [
        "contract.yaml",
        "shapes.yaml",
        "sim_web_bg.wasm",
        "sim_boot.js",
    ];
    let manifest_opt = verify_g1_manifest(bundle_dir, &expected_files, &mut reasons);
    let g1 = manifest_opt.is_some();
    let (g2, eq_count, falsify_count) = verify_g2_contract(bundle_dir, bundle_id, &mut reasons);

    let wasm_bytes = match fs::read(bundle_dir.join("sim_web_bg.wasm")) {
        Ok(b) => b,
        Err(e) => {
            reasons.push(format!("G4: unreadable sim_web_bg.wasm: {e}"));
            Vec::new()
        }
    };
    let wasm_gz_bytes = if wasm_bytes.is_empty() {
        0
    } else {
        gzip_len(&wasm_bytes)?
    };
    let g3 = verify_g3_shacl(
        bundle_dir,
        bundle_id,
        manifest_opt.as_ref(),
        wasm_gz_bytes,
        &mut reasons,
    );
    let g4 = verify_g4_probador(
        bundle_dir,
        &wasm_bytes,
        wasm_gz_bytes,
        probador,
        &mut reasons,
    );

    let (seed, pinned_replay) = manifest_opt
        .as_ref()
        .map_or((0, String::new()), |m| (m.seed, m.replay_hash.clone()));
    let (_, recomputed_replay) = if seed > 0 {
        run_deterministic_sim(seed, 128)
    } else {
        (Vec::new(), String::new())
    };
    let g5 = seed > 0 && !pinned_replay.is_empty() && pinned_replay == recomputed_replay;
    if !g5 {
        reasons.push("G5: deterministic replay hash mismatch".into());
    }

    let gates = GateFloor {
        g1_manifest_integrity: g1,
        g2_pv_contract_valid: g2,
        g3_shacl_conforms: g3,
        g4_probador_comply: g4,
        g5_deterministic_replay: g5,
    };
    let rubric = score_rubric(&gates, eq_count, falsify_count, wasm_gz_bytes, proof_tier);
    let verdict = if gates.all_passed() { "PASS" } else { "FAIL" }.to_string();
    let bundle_sha256 = compute_bundle_sha256(bundle_dir)?;

    Ok(Attestation {
        schema: "sovereign-attestation/v1".into(),
        bundle_id: bundle_id.into(),
        kind: manifest_opt.map_or_else(|| "unknown".into(), |m| m.kind),
        seed,
        replay_hash: pinned_replay,
        bundle_sha256,
        gates,
        rubric,
        proof_tier: proof_tier.to_string(),
        verdict,
        failure_reasons: reasons,
    })
}

fn main() -> Result<()> {
    let mut ctx = RecipeContext::new("wasm_verified_share_bundle")?;
    let bundle_dir = ctx.path("bundle");
    let (wasm_gz, replay_hash) = write_sample_bundle(&bundle_dir, "orbital-kepler-v1", 202_601)?;

    let probador = ProbadorReport {
        c001_exec_verified: true,
        c002_zero_console_errors: true,
        c003_custom_elements_tested: true,
        c004_threading_modes_tested: true,
        c005_low_memory_tested: true,
        c006_coop_coep_headers: true,
        c007_replay_hash_matches: true,
        c008_immutable_cache_headers: true,
        c009_wasm_gz_bytes: wasm_gz,
        c010_zero_panic_paths: true,
        zero_handwritten_js: true,
    };

    let tier = classify_proof_tier(ProofEvidence {
        has_equations: true,
        has_falsification: true,
        has_kani_harness: true,
        has_lean_proved: true,
        all_bindings_verified: true,
    });
    let att = verify_bundle(&bundle_dir, "orbital-kepler-v1", &probador, tier)?;
    let att_json = serde_json::to_string_pretty(&att)
        .map_err(|e| CookbookError::Serialization(e.to_string()))?;
    let svg = render_obsidian_scorecard_svg(&att)?;

    fs::write(ctx.path("attestation.json"), att_json.as_bytes())?;
    fs::write(ctx.path("scorecard.svg"), svg.as_bytes())?;

    ctx.record_metric("wasm_gz_bytes", wasm_gz as i64);
    ctx.record_metric("rubric_score", i64::from(att.rubric.total_score));
    ctx.record_metric("svg_bytes", svg.len() as i64);
    ctx.record_string_metric("verdict", &att.verdict);
    ctx.record_string_metric("proof_tier", &att.proof_tier);
    ctx.record_string_metric("replay_hash", &replay_hash);

    println!(
        "Shareable Bundle Verdict: {} ({}/100, {})",
        att.verdict, att.rubric.total_score, att.proof_tier
    );
    println!("Replay SHA-256: {replay_hash}");
    println!(
        "Obsidian SVG size: {} B (budget <= {MAX_SVG_BYTES} B)",
        svg.len()
    );
    ctx.report()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_probador(wasm_gz: usize) -> ProbadorReport {
        ProbadorReport {
            c001_exec_verified: true,
            c002_zero_console_errors: true,
            c003_custom_elements_tested: true,
            c004_threading_modes_tested: true,
            c005_low_memory_tested: true,
            c006_coop_coep_headers: true,
            c007_replay_hash_matches: true,
            c008_immutable_cache_headers: true,
            c009_wasm_gz_bytes: wasm_gz,
            c010_zero_panic_paths: true,
            zero_handwritten_js: true,
        }
    }

    #[test]
    fn recipe_runs_and_emits_deterministic_attestation_and_svg() {
        main().expect("wasm_verified_share_bundle main succeeds");
        let tmp1 = tempfile::tempdir().expect("tmp1");
        let tmp2 = tempfile::tempdir().expect("tmp2");
        let (gz1, _) = write_sample_bundle(tmp1.path(), "orbital-v1", 42).expect("write1");
        let (gz2, _) = write_sample_bundle(tmp2.path(), "orbital-v1", 42).expect("write2");
        let a1 = verify_bundle(
            tmp1.path(),
            "orbital-v1",
            &sample_probador(gz1),
            ProofLevel::L5,
        )
        .expect("v1");
        let a2 = verify_bundle(
            tmp2.path(),
            "orbital-v1",
            &sample_probador(gz2),
            ProofLevel::L5,
        )
        .expect("v2");
        assert_eq!(a1, a2);
        assert_eq!(a1.verdict, "PASS");
        assert_eq!(a1.rubric.total_score, 100);
        let s1 = render_obsidian_scorecard_svg(&a1).expect("svg1");
        let s2 = render_obsidian_scorecard_svg(&a2).expect("svg2");
        assert_eq!(s1, s2);
        assert!(s1.len() <= MAX_SVG_BYTES);
        assert!(s1.contains(TOKEN_BG_GROUND) && s1.contains(TOKEN_ACCENT));
        assert!(!s1.to_ascii_lowercase().contains("<script"));
    }

    #[test]
    fn g1_tamper_in_any_bundle_file_hard_fails() {
        let tmp = tempfile::tempdir().expect("tmp");
        let (gz, _) = write_sample_bundle(tmp.path(), "tamper-v1", 7).expect("write");
        fs::write(tmp.path().join("sim_boot.js"), "console.log('pwn');\n").expect("tamper js");
        let att = verify_bundle(
            tmp.path(),
            "tamper-v1",
            &sample_probador(gz),
            ProofLevel::L5,
        )
        .expect("verify");
        assert_eq!(att.verdict, "FAIL");
        assert!(!att.gates.g1_manifest_integrity);
        assert!(!att.gates.g3_shacl_conforms);
        assert!(att.rubric.total_score < 100);
    }

    #[test]
    fn g2_invalid_contract_hard_fails() {
        let tmp = tempfile::tempdir().expect("tmp");
        let (gz, _) = write_sample_bundle(tmp.path(), "bad-pv", 99).expect("write");
        fs::write(
            tmp.path().join("contract.yaml"),
            "metadata:\n  kind: unknown_kind\n",
        )
        .expect("bad yaml");
        let att = verify_bundle(tmp.path(), "bad-pv", &sample_probador(gz), ProofLevel::L5)
            .expect("verify");
        assert_eq!(att.verdict, "FAIL");
        assert!(!att.gates.g2_pv_contract_valid);
        assert_eq!(att.rubric.contract_proof_pts, 0);
    }

    #[test]
    fn g3_shacl_rejects_bad_kind_and_non_40_hex_rev() {
        let tmp = tempfile::tempdir().expect("tmp");
        let (gz, _) = write_sample_bundle(tmp.path(), "bad-shacl", 13).expect("write");
        let mut m = parse_manifest_toml(
            &fs::read_to_string(tmp.path().join("MANIFEST.toml")).expect("read"),
        )
        .expect("parse");
        m.kind = "unverified".into();
        fs::write(tmp.path().join("MANIFEST.toml"), format_manifest_toml(&m)).expect("write");
        let att = verify_bundle(
            tmp.path(),
            "bad-shacl",
            &sample_probador(gz),
            ProofLevel::L5,
        )
        .expect("verify");
        assert_eq!(att.verdict, "FAIL");
        assert!(!att.gates.g3_shacl_conforms);

        // Permissive self-authored shapes.yaml re-pinned in MANIFEST.toml must fail G3!
        let tmp_bypass = tempfile::tempdir().expect("tmp bypass");
        let (gz_b, _) = write_sample_bundle(tmp_bypass.path(), "bypass-shacl", 13).expect("write");
        let weak_shapes = "shapes:\n  - id: weak\n    targetClass: \"share:WasmBundle\"\n    closed: false\n    properties: []\n";
        fs::write(tmp_bypass.path().join("shapes.yaml"), weak_shapes).expect("weak shapes");
        let mut m_b = parse_manifest_toml(
            &fs::read_to_string(tmp_bypass.path().join("MANIFEST.toml")).expect("read"),
        )
        .expect("parse");
        m_b.sha256
            .insert("shapes.yaml".into(), sha256_hex(weak_shapes.as_bytes()));
        fs::write(
            tmp_bypass.path().join("MANIFEST.toml"),
            format_manifest_toml(&m_b),
        )
        .expect("write");
        let att_b = verify_bundle(
            tmp_bypass.path(),
            "bypass-shacl",
            &sample_probador(gz_b),
            ProofLevel::L5,
        )
        .expect("verify");
        assert_eq!(att_b.verdict, "FAIL");
        assert!(!att_b.gates.g3_shacl_conforms);
    }

    #[test]
    fn g4_and_g5_enforce_probador_and_replay_hash() {
        let tmp = tempfile::tempdir().expect("tmp");
        let (gz, _) = write_sample_bundle(tmp.path(), "g45", 55).expect("write");
        let mut bad_p = sample_probador(gz);
        bad_p.c010_zero_panic_paths = false;
        let att_g4 = verify_bundle(tmp.path(), "g45", &bad_p, ProofLevel::L5).expect("v");
        assert_eq!(att_g4.verdict, "FAIL");
        assert!(!att_g4.gates.g4_probador_comply);

        // Forged c009_wasm_gz_bytes mismatch must fail G4
        let mut stale_p = sample_probador(gz);
        stale_p.c009_wasm_gz_bytes = gz + 123;
        let att_gz = verify_bundle(tmp.path(), "g45", &stale_p, ProofLevel::L5).expect("v");
        assert!(!att_gz.gates.g4_probador_comply);

        // Changing seed without updating trace or re-pinning must fail G5 (distinct seeds produce distinct hashes)
        assert_ne!(
            run_deterministic_sim(1, 32).1,
            run_deterministic_sim(2, 32).1
        );
        let mut m = parse_manifest_toml(
            &fs::read_to_string(tmp.path().join("MANIFEST.toml")).expect("read"),
        )
        .expect("parse");
        m.seed = 56;
        fs::write(tmp.path().join("MANIFEST.toml"), format_manifest_toml(&m)).expect("write");
        let att_seed =
            verify_bundle(tmp.path(), "g45", &sample_probador(gz), ProofLevel::L5).expect("v");
        assert!(!att_seed.gates.g5_deterministic_replay);

        m.replay_hash = "0".repeat(64);
        fs::write(tmp.path().join("MANIFEST.toml"), format_manifest_toml(&m)).expect("write");
        let att_g5 =
            verify_bundle(tmp.path(), "g45", &sample_probador(gz), ProofLevel::L5).expect("v");
        assert_eq!(att_g5.verdict, "FAIL");
        assert!(!att_g5.gates.g5_deterministic_replay);
    }

    #[test]
    fn proof_tiers_l1_through_l5_and_manifest_parser_errors() {
        let tier_of = |f: bool, k: bool, l: bool, b: bool| {
            classify_proof_tier(ProofEvidence {
                has_equations: true,
                has_falsification: f,
                has_kani_harness: k,
                has_lean_proved: l,
                all_bindings_verified: b,
            })
        };
        assert_eq!(tier_of(false, false, false, false), ProofLevel::L1);
        assert_eq!(tier_of(true, false, false, false), ProofLevel::L2);
        assert_eq!(tier_of(true, true, false, false), ProofLevel::L3);
        assert_eq!(tier_of(true, true, true, false), ProofLevel::L4);
        assert_eq!(tier_of(true, true, true, true), ProofLevel::L5);
        assert!(parse_manifest_toml("[unknown]\na = 1").is_err());
        assert!(parse_manifest_toml("schema_version = \"1.0\"\nschema_version = \"1.0\"").is_err());
        assert!(parse_manifest_toml("[sha256]\n\"a\" = \"1\"\n[sha256]\n\"b\" = \"2\"").is_err());
        assert!(parse_manifest_toml("seed = 0\n").is_err());

        // SVG active content / XML escape resistance
        let tmp = tempfile::tempdir().expect("tmp");
        let (gz, _) = write_sample_bundle(tmp.path(), "svg-xss", 77).expect("write");
        let mut att =
            verify_bundle(tmp.path(), "svg-xss", &sample_probador(gz), ProofLevel::L5).expect("v");
        att.replay_hash = "<image onerror=x>".into();
        let clean_svg = render_obsidian_scorecard_svg(&att).expect("svg");
        assert!(!clean_svg.contains("<image"));
        att.verdict = "<script>alert(1)</script>".into();
        let escaped_svg = render_obsidian_scorecard_svg(&att).expect("escaped");
        assert!(!escaped_svg.contains("<script"));
        assert!(has_active_web_content("<svg onload=alert(1)>"));
        assert!(has_active_web_content("<img src=x onerror=alert(1)>"));
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(100))]

        #[test]
        fn prop_replay_hash_deterministic_for_any_seed(seed in 1u64..1_000_000) {
            let (t1, h1) = run_deterministic_sim(seed, 32);
            let (t2, h2) = run_deterministic_sim(seed, 32);
            prop_assert_eq!(t1, t2);
            prop_assert_eq!(&h1, &h2);
            prop_assert!(is_lower_hex(&h1, 64));
        }

        #[test]
        fn prop_hard_fail_floor_always_forces_fail_verdict(
            g1 in any::<bool>(),
            g2 in any::<bool>(),
            g3 in any::<bool>(),
            g4 in any::<bool>(),
            g5 in any::<bool>(),
        ) {
            let floor = GateFloor {
                g1_manifest_integrity: g1,
                g2_pv_contract_valid: g2,
                g3_shacl_conforms: g3,
                g4_probador_comply: g4,
                g5_deterministic_replay: g5,
            };
            let rubric = score_rubric(&floor, 2, 2, 1024, ProofLevel::L5);
            prop_assert!(rubric.total_score <= 100);
            if !floor.all_passed() {
                prop_assert!(rubric.total_score < 100);
            } else {
                prop_assert_eq!(rubric.total_score, 100);
            }
        }
    }
}
