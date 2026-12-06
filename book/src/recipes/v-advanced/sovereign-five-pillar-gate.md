# Sovereign 5-Pillar Quality Gate

> **Status**: Verified | **Contract**: [`sovereign-five-pillar-gate-v1.yaml`](../../../../contracts/sovereign-five-pillar-gate-v1.yaml) | **pv Status**: L3 (Lean 4 + Kani backed; CB-1308 L5)

Unconditional five-pillar Sovereign CI release gate demonstrating **anti-vacuity** (finding `0` files, `0` routes, `0` SHACL focus nodes, or `0` scripts is a hard failure, never a pass) and **Jidoka fail-closed** enforcement across:

1. **`cargo-llvm-cov`** (`100%` line coverage, `files_measured >= 1`)
2. **`probador`** (`100%` browser E2E routes, non-blank canvas, `C001..=C010`)
3. **`pv` + SHACL** (`0` contract errors, sigma gate pass, non-vacuous RDF focus nodes `>= 1`, `0` SHACL violations)
4. **`pmat comply`** (`files_checked >= 1`, `0` comply failures, TDG Grade A minimum)
5. **`bashrs lint`** (`scripts_checked >= 1`, `0` errors, `0` warnings)

## Run & Self-Test

```bash
cargo run --example adv_sovereign_five_pillar_gate -- --self-test
cargo test --example adv_sovereign_five_pillar_gate
./scripts/check_sovereign_five_pillar.sh --self-test
```

## Full Self-Testing Gate Example

```rust,ignore
{{#include ../../../../examples/advanced/adv_sovereign_five_pillar_gate.rs}}
```

## Self-Testing CI Shell Verifier

```bash,ignore
{{#include ../../../../scripts/check_sovereign_five_pillar.sh}}
```
