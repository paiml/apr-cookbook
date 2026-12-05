#!/usr/bin/env bash
# test_gate_hardening.sh — Regression & anti-vacuity suite for CI gate scripts.
# Proves silent-pass / fail-open / vacuous defects in:
#   - scripts/architecture-demos-gen.sh
#   - scripts/finetune-gen.sh
#   - scripts/check_recipe_argv_surface.sh
#
# Usage: bash tests/test_gate_hardening.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
[ -n "$TMP_BASE" ] || TMP_BASE=/tmp
WORK="$(mktemp -d "${TMP_BASE}/gate-harden.XXXXXX")"
case "$WORK" in
    "${TMP_BASE}"/gate-harden.*) ;;
    *) echo "REFUSED: unexpected mktemp path: $WORK" >&2; exit 2 ;;
esac
safe_rm_dir() {
    local target="$1"
    if [ -n "$target" ] && [ "$target" != "/" ] && [ -d "$target" ]; then
        case "$target" in
            "${TMP_BASE}"/gate-harden.*) rm -rf -- "$target" ;;
            *) echo "REFUSED: rm outside temp dir: $target" >&2; return 2 ;;
        esac
    fi
}
trap 'safe_rm_dir "$WORK"' EXIT

fail=0
cases=0

check_rc() {
    local label="$1" want="$2" got="$3"
    cases=$((cases + 1))
    if [ "$got" -eq "$want" ]; then
        printf 'ok    %s (rc %d)\n' "$label" "$got"
    else
        printf 'FAIL  %s (got rc %d, want rc %d)\n' "$label" "$got" "$want" >&2
        fail=$((fail + 1))
    fi
}

# ── Fixture 1: minimal architecture-demos repo ───────────────────────────────
setup_arch_repo() {
    local d="$1"
    safe_rm_dir "$d"
    mkdir -p "$d/scripts" \
             "$d/docs/specifications/architecture-demos" \
             "$d/examples/inference" \
             "$d/contracts"
    cp "$REPO_ROOT/scripts/architecture-demos-gen.sh" "$d/scripts/"
    cat > "$d/docs/specifications/architecture-demos/manifest.yaml" <<'YAML'
version: "1.0.0"
summary:
  certified: 1
  in_progress: 0
  blocked: 1
  total: 2
families:
  - name: llama
    status: certified
    recipe_path: examples/inference/inference_llama_smoke.rs
    provable_contract: contracts/inference-llama-smoke-v1.yaml
    citation: "Test (2026)"
  - name: future_arch
    status: blocked
    recipe_path: ""
    provable_contract: ""
    citation: "Test (2026)"
YAML
    printf '**Totals:** 1 certified · 0 in-progress · 1 blocked · **2 total**\n' \
        > "$d/docs/specifications/architecture-demos/coverage-matrix.md"
    printf '// smoke\n' > "$d/examples/inference/inference_llama_smoke.rs"
    printf 'metadata: {}\n' > "$d/contracts/inference-llama-smoke-v1.yaml"
    cat > "$d/Cargo.toml" <<'TOML'
[[example]]
name = "inference_llama_smoke"
path = "examples/inference/inference_llama_smoke.rs"
TOML
}

arch_run() {
    local d="$1"
    shift
    local rc=0
    bash "$d/scripts/architecture-demos-gen.sh" "$@" >/dev/null 2>&1 || rc=$?
    printf '%d' "$rc"
}

# 1. Clean baseline passes
setup_arch_repo "$WORK/arch"
check_rc "arch-demos: clean certified fixture passes" 0 "$(arch_run "$WORK/arch" --check)"

# 2. Deleting a certified family's recipe file MUST fail (was silent pass!)
setup_arch_repo "$WORK/arch"
rm -f "$WORK/arch/examples/inference/inference_llama_smoke.rs"
check_rc "arch-demos MUST-RED: deleted certified recipe file" 1 "$(arch_run "$WORK/arch" --check)"

# 3. Removing a certified family's Cargo.toml [[example]] MUST fail (was silent pass!)
setup_arch_repo "$WORK/arch"
: > "$WORK/arch/Cargo.toml"
check_rc "arch-demos MUST-RED: missing certified Cargo.toml example" 1 "$(arch_run "$WORK/arch" --check)"

# 4. Commented-out Cargo.toml [[example]] MUST fail (was regex false pass!)
setup_arch_repo "$WORK/arch"
printf '# name = "inference_llama_smoke"\n' > "$WORK/arch/Cargo.toml"
check_rc "arch-demos MUST-RED: commented-out Cargo.toml example" 1 "$(arch_run "$WORK/arch" --check)"

# 5. Misspelled/unknown family status MUST fail (was silently dropped!)
setup_arch_repo "$WORK/arch"
cat >> "$WORK/arch/docs/specifications/architecture-demos/manifest.yaml" <<'YAML'
  - name: typo_arch
    status: in_progress
    recipe_path: examples/inference/inference_typo_smoke.rs
    provable_contract: contracts/inference-typo-smoke-v1.yaml
    citation: "Test (2026)"
YAML
check_rc "arch-demos MUST-RED: misspelled status (in_progress)" 1 "$(arch_run "$WORK/arch" --check)"

# 6. Empty families list MUST refuse (anti-vacuity, rc 2)
setup_arch_repo "$WORK/arch"
cat > "$WORK/arch/docs/specifications/architecture-demos/manifest.yaml" <<'YAML'
version: "1.0.0"
summary:
  certified: 0
  in_progress: 0
  blocked: 0
  total: 0
families: []
YAML
printf '**Totals:** 0 certified · 0 in-progress · 0 blocked · **0 total**\n' \
    > "$WORK/arch/docs/specifications/architecture-demos/coverage-matrix.md"
check_rc "arch-demos MUST-REFUSE: zero families (anti-vacuity)" 2 "$(arch_run "$WORK/arch" --check)"

# 7. Unknown CLI flag MUST refuse (rc 2)
setup_arch_repo "$WORK/arch"
check_rc "arch-demos MUST-REFUSE: unknown CLI flag" 2 "$(arch_run "$WORK/arch" --check --bogus-flag)"

# 8. --self-test exists and passes
rc=0
bash "$REPO_ROOT/scripts/architecture-demos-gen.sh" --self-test >/dev/null 2>&1 || rc=$?
check_rc "arch-demos: --self-test passes" 0 "$rc"

# ── Fixture 2: minimal fine-tuning-cookbook repo ─────────────────────────────
setup_ft_repo() {
    local d="$1"
    safe_rm_dir "$d"
    mkdir -p "$d/scripts" \
             "$d/docs/specifications/fine-tuning-cookbook" \
             "$d/contracts" \
             "$d/tests/fixtures/finetune/t1_demo"
    cp "$REPO_ROOT/scripts/finetune-gen.sh" "$d/scripts/"
    cat > "$d/docs/specifications/fine-tuning-cookbook/manifest.yaml" <<'YAML'
version: "1.0.0"
summary:
  total: 1
  certified: 0
  planned: 1
  tier_1: 1
  tier_2: 0
  tier_3: 0
  tier_4: 0
recipes:
  - id: t1_demo
    tier: 1
    technique: sft
    base_family: llama
    status: planned
    falsifier: "loss decreases"
YAML
    printf '**Totals:** 0 certified · 1 planned · **1 total** across 4 tiers\n' \
        > "$d/docs/specifications/fine-tuning-cookbook/coverage-matrix.md"
    printf 'metadata: {}\n' > "$d/contracts/finetune-t1-demo-v1.yaml"
}

ft_run() {
    local d="$1"
    shift
    local rc=0
    bash "$d/scripts/finetune-gen.sh" "$@" >/dev/null 2>&1 || rc=$?
    printf '%d' "$rc"
}

# 9. Clean baseline passes
setup_ft_repo "$WORK/ft"
check_rc "finetune: clean fixture passes" 0 "$(ft_run "$WORK/ft" --check)"

# 10. Tampered summary.tier_1 MUST fail (was silent pass!)
setup_ft_repo "$WORK/ft"
sed -i 's/tier_1: 1/tier_1: 99/' "$WORK/ft/docs/specifications/fine-tuning-cookbook/manifest.yaml"
check_rc "finetune MUST-RED: stale summary.tier_1" 1 "$(ft_run "$WORK/ft" --check)"

# 11. Unknown recipe status MUST fail (was silent pass when summary matched)
setup_ft_repo "$WORK/ft"
cat > "$WORK/ft/docs/specifications/fine-tuning-cookbook/manifest.yaml" <<'YAML'
version: "1.0.0"
summary:
  total: 1
  certified: 0
  planned: 0
  tier_1: 1
  tier_2: 0
  tier_3: 0
  tier_4: 0
recipes:
  - id: t1_demo
    tier: 1
    technique: sft
    base_family: llama
    status: bogus_status
    falsifier: "loss decreases"
YAML
printf '**Totals:** 0 certified · 0 planned · **1 total** across 4 tiers\n' \
    > "$WORK/ft/docs/specifications/fine-tuning-cookbook/coverage-matrix.md"
check_rc "finetune MUST-RED: unknown recipe status" 1 "$(ft_run "$WORK/ft" --check)"

# 12. Invalid recipe tier MUST fail
setup_ft_repo "$WORK/ft"
cat > "$WORK/ft/docs/specifications/fine-tuning-cookbook/manifest.yaml" <<'YAML'
version: "1.0.0"
summary:
  total: 1
  certified: 0
  planned: 1
  tier_1: 0
  tier_2: 0
  tier_3: 0
  tier_4: 0
recipes:
  - id: t1_demo
    tier: 99
    technique: sft
    base_family: llama
    status: planned
    falsifier: "loss decreases"
YAML
check_rc "finetune MUST-RED: invalid recipe tier (99)" 1 "$(ft_run "$WORK/ft" --check)"

# 13. Empty recipes list MUST refuse (anti-vacuity, rc 2)
setup_ft_repo "$WORK/ft"
cat > "$WORK/ft/docs/specifications/fine-tuning-cookbook/manifest.yaml" <<'YAML'
version: "1.0.0"
summary:
  total: 0
  certified: 0
  planned: 0
  tier_1: 0
  tier_2: 0
  tier_3: 0
  tier_4: 0
recipes: []
YAML
printf '**Totals:** 0 certified · 0 planned · **0 total** across 4 tiers\n' \
    > "$WORK/ft/docs/specifications/fine-tuning-cookbook/coverage-matrix.md"
check_rc "finetune MUST-REFUSE: zero recipes (anti-vacuity)" 2 "$(ft_run "$WORK/ft" --check)"

# 14. Unknown CLI flag MUST refuse (rc 2)
setup_ft_repo "$WORK/ft"
check_rc "finetune MUST-REFUSE: unknown CLI flag" 2 "$(ft_run "$WORK/ft" --check --bogus-flag)"

# 15. --self-test exists and passes
rc=0
bash "$REPO_ROOT/scripts/finetune-gen.sh" --self-test >/dev/null 2>&1 || rc=$?
check_rc "finetune: --self-test passes" 0 "$rc"

# ── Fixture 3: argv-surface unknown verb without flags + bashrs lint ─────────
mkdir -p "$WORK/no-flags-dir"
cp "$REPO_ROOT/tests/fixtures/argv-surface/refuse/unknown-verb-no-flags.yaml" "$WORK/no-flags-dir/"
rc=0
bash "$REPO_ROOT/scripts/check_recipe_argv_surface.sh" \
    "$REPO_ROOT/tests/fixtures/argv-surface/fake-apr.sh" \
    "$WORK/no-flags-dir" >/dev/null 2>&1 || rc=$?
check_rc "argv-surface MUST-RED: unknown verb with zero --flags" 1 "$rc"

if command -v bashrs >/dev/null 2>&1; then
    rc=0
    bashrs lint --level error "$REPO_ROOT/scripts/check_recipe_argv_surface.sh" >/dev/null 2>&1 || rc=$?
    check_rc "argv-surface: bashrs lint --level error clean" 0 "$rc"
fi

printf 'test_gate_hardening: %d case(s) run, %d failed\n' "$cases" "$fail"
[ "$fail" -eq 0 ]
