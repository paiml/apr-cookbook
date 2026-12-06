# Shareable Verified WASM Bundle

> **Status**: Verified | **Contract**: [`shareable-wasm-bundle-v1.yaml`](../../../../contracts/shareable-wasm-bundle-v1.yaml) | **pv Status**: L3 (Lean 4 + Kani backed; CB-1308 L5)

Canonical 3-file shareable verification bundle (`contract.yaml` + `shapes.yaml` + `MANIFEST.toml`) paired with `probador` WASM browser compliance (`C001..=C010`, `<= 65 KiB` gzipped WASM, zero hand-written JavaScript), deterministic seed replay hashing, `G1..=G5` Jidoka hard-fail floor, un-gameable 100-point rubric (`L1..=L5`), and deterministic `attestation.json` + zero-JS Obsidian SVG scorecard badge (`<= 4,000 B`).

## Hard-Fail Compliance Floor (`G1..=G5`)

| Gate | Enforced Invariant | Failure Mode |
|------|-------------------|--------------|
| `G1` | `MANIFEST.toml` 40-hex `aprender_rev`, 64-hex `replay_hash`, SHA-256 checksums across all bundle files | Refused immediately on any tampered or missing file |
| `G2` | In-process `provable_contracts` (`pv`) YAML parsing, schema validation, and non-empty obligations | Refused immediately on missing equations or falsification tests |
| `G3` | W3C SHACL Core closed-world validation over deterministic RDF triples (no blank nodes, anti-vacuity focus count >= 1) | Refused immediately on invalid datatype, pattern, or 0 focus nodes |
| `G4` | `probador` `C001..=C010` browser matrix, `\0asm` header, `<= 65 KiB` gzipped WASM, zero hand-written JS | Refused immediately on panic path or script injection |
| `G5` | Deterministic seeded simulation trace SHA-256 reproduces `MANIFEST.toml` `replay_hash` | Refused immediately on seed or trace divergence |

## Run & Falsify

```bash
cargo run --example wasm_verified_share_bundle
cargo test --example wasm_verified_share_bundle
```

## Full Verified Implementation

```rust,ignore
{{#include ../../../../examples/wasm/wasm_verified_share_bundle.rs}}
```
