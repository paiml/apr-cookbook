# Build Your Own Verified Game Studio

> **Status**: Verified | **Contract**: [`verified-game-studio-v1.yaml`](../../../../contracts/verified-game-studio-v1.yaml) | **pv Status**: L3 (Lean 4 + Kani backed; CB-1308 L5)

Build a deterministic fixed-timestep (`1/60 s`) 3D/2D arena & gothic boss duel where the opponent AI (`PolicyMlp`, `6 -> 8 tanh -> 4 sigmoid`) is loaded from an Ed25519-signed LZ4-compressed `APR2` binary container (`.apr`), while five provable contract gates guard every tick against physics or conservation drift.

## Five Game Studio Contract Gates

| Gate | Contract Invariant | Paired Break-It Mutant |
|------|-------------------|------------------------|
| `bounds_ok` | Player, boss, and duel ball remain clamped within closed arena half-extent `ARENA_HALF - r` | `Mutant::DisableBounds` |
| `energy_ok` | Elastic duel projectile conserves `||v_ball|| == v0` and `.apr` policy velocity stays within `BOSS_MAX_SPEED` | `Mutant::SurgeEnergy` |
| `pillar_ok` | Circular clearance push-out keeps all actors outside the four arena pillars | `Mutant::DisablePillarPushout` |
| `los_ok` | Analytical ray-circle Sunlight beam cannot pierce blocking pillars | `Mutant::BypassLosOcclusion` |
| `termination_ok` | Active + collected relics conserve `RELIC_TOTAL = 3` and episodes terminate within `MAX_TICKS = 900` | `Mutant::DropRelicCounter` |

## Run & Falsify

```bash
cargo run --example wasm_verified_game_studio
cargo test --example wasm_verified_game_studio
```

## Full Verified Implementation

```rust,ignore
{{#include ../../../../examples/wasm/wasm_verified_game_studio.rs}}
```
