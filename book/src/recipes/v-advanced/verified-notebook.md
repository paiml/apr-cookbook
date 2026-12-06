# Verified Electronic Notebook (`kind = "notebook"`)

> **Status**: Verified | **Contract**: [`verified-notebook-v1.yaml`](../../../../contracts/verified-notebook-v1.yaml) | **pv Status**: L3 (Lean 4 + Kani backed; CB-1308 L5)

Declarative scientific notebook runtime implementing `kind = "notebook"` execution with anti-vacuity (`0` cells refused), strictly monotonic cell order (`1..=N` — rejecting skipped, duplicate, out-of-order, or forward dependencies), per-cell IEEE-754 canonical byte SHA-256 pinning, cumulative genesis hash chaining, in-process `pv` contract validation, and deterministic zero-JS static HTML + Obsidian SVG fallback export (`<= 4,000 B` SVG).

## Execution & Pinning Guarantees

1. **Monotonic `1..=N` Ordering**: Cell indices must match `1, 2, ..., N` without gaps or reordered execution, and `depends_on` references may only point to strictly earlier cells (`1..cell_id`).
2. **SHA-256 Cell Pinning & Genesis Chain**: Each executed output slice is normalized (`-0.0 -> +0.0`, NaN/Inf forbidden), hashed to 64-hex SHA-256, checked against `pinned_output_sha256`, and chained into `chain_head`. Stale downstream cells fail closed immediately.
3. **Zero-JS Static HTML + SVG Fallback**: Exports a self-contained static HTML viewer with an inline `<= 4,000 B` Obsidian SVG status bar chart and asserts zero `<script>`, `javascript:`, or inline event handlers.

## Run & Falsify

```bash
cargo run --example adv_verified_notebook
cargo test --example adv_verified_notebook
```

## Full Verified Implementation

```rust,ignore
{{#include ../../../../examples/advanced/adv_verified_notebook.rs}}
```
