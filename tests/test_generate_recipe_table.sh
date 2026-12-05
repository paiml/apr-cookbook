#!/usr/bin/env bash
# test_generate_recipe_table.sh — Parity, fail-closed, anti-vacuity, and performance
# regression test for scripts/generate-recipe-table.sh.
#
# Usage: bash tests/test_generate_recipe_table.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
[ -n "$TMP_BASE" ] || TMP_BASE=/tmp
WORK="$(mktemp -d "${TMP_BASE}/recipe-table-test.XXXXXX")"
case "$WORK" in
    "${TMP_BASE}"/recipe-table-test.*) ;;
    *) echo "REFUSED: unexpected mktemp path: $WORK" >&2; exit 2 ;;
esac

safe_rm_dir() {
    local target="$1"
    if [ -n "$target" ] && [ "$target" != "/" ] && [ -d "$target" ]; then
        case "$target" in
            "${TMP_BASE}"/recipe-table-test.*) rm -rf -- "$target" ;;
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

setup_fixture() {
    local d="$1"
    safe_rm_dir "$d"
    mkdir -p "$d/scripts" \
             "$d/examples/creation" \
             "$d/examples/gpu" \
             "$d/examples/wasm" \
             "$d/examples/distributed" \
             "$d/examples/serverless"
    cp "$REPO_ROOT/scripts/generate-recipe-table.sh" "$d/scripts/"
    cat > "$d/Cargo.toml" <<'TOML'
[package]
name = "fixture"
version = "0.1.0"

[[example]]
name = "basic_cpu"
path = "examples/creation/basic_cpu.rs"

[[example]]
name = "multi_hw"
path = "examples/gpu/multi_hw.rs"

[[example]]
name = "wasm_by_cat"
path = "examples/wasm/wasm_by_cat.rs"

[[example]]
name = "dist_by_cat"
path = "examples/distributed/dist_by_cat.rs"

[[example]]
name = "srv_by_cat"
path = "examples/serverless/srv_by_cat.rs"
TOML
    printf 'fn main() {}\n' > "$d/examples/creation/basic_cpu.rs"
    printf '// avx512 NEON CudaDevice WebGPU\nfn main() {}\n' > "$d/examples/gpu/multi_hw.rs"
    printf 'fn main() {}\n' > "$d/examples/wasm/wasm_by_cat.rs"
    printf 'fn main() {}\n' > "$d/examples/distributed/dist_by_cat.rs"
    printf 'fn main() {}\n' > "$d/examples/serverless/srv_by_cat.rs"
    cat > "$d/README.md" <<'MD'
# Fixture

<!-- RECIPE-TABLE-START -->
placeholder
<!-- RECIPE-TABLE-END -->

Footer line must survive.
MD
}

# 1. Fixture update + check + all badge assertions
setup_fixture "$WORK/fx"
rc=0
bash "$WORK/fx/scripts/generate-recipe-table.sh" --update >/dev/null 2>&1 || rc=$?
check_rc "fixture: --update succeeds" 0 "$rc"
rc=0
bash "$WORK/fx/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
check_rc "fixture: --check passes after --update" 0 "$rc"

cases=$((cases + 1))
if grep -q 'basic_cpu.*-cpu-lightgrey' "$WORK/fx/README.md" \
    && grep -q 'multi_hw.*-x86__64-blue.*-aarch64-blue.*-cuda-76b900.*-wgpu-green' "$WORK/fx/README.md" \
    && grep -q 'wasm_by_cat.*-wasm-purple' "$WORK/fx/README.md" \
    && grep -q 'dist_by_cat.*-distributed-red' "$WORK/fx/README.md" \
    && grep -q 'srv_by_cat.*-serverless-yellow' "$WORK/fx/README.md" \
    && grep -q 'Footer line must survive\.' "$WORK/fx/README.md"; then
    echo "ok    fixture: all 8 device badge rules + footer preserved"
else
    echo "FAIL  fixture: generated badges or footer mismatch" >&2
    fail=$((fail + 1))
fi

# 2. Missing example source file MUST fail even when README already lists it as cpu
setup_fixture "$WORK/fx"
bash "$WORK/fx/scripts/generate-recipe-table.sh" --update >/dev/null 2>&1
rm -f "$WORK/fx/examples/creation/basic_cpu.rs"
rc=0
bash "$WORK/fx/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
check_rc "MUST-RED: missing example source file refused" 1 "$rc"

# 3. Zero examples in Cargo.toml MUST refuse (anti-vacuity, rc 2)
setup_fixture "$WORK/fx"
printf '[package]\nname = "empty"\nversion = "0.1.0"\n' > "$WORK/fx/Cargo.toml"
rc=0
bash "$WORK/fx/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
check_rc "MUST-REFUSE: zero examples in Cargo.toml (anti-vacuity)" 2 "$rc"

# 4. Missing END_MARKER MUST fail on --update without deleting README footer
setup_fixture "$WORK/fx"
printf '# Fixture\n<!-- RECIPE-TABLE-START -->\nFooter stays\n' > "$WORK/fx/README.md"
rc=0
bash "$WORK/fx/scripts/generate-recipe-table.sh" --update >/dev/null 2>&1 || rc=$?
check_rc "MUST-RED: missing END_MARKER rejected on --update" 1 "$rc"
cases=$((cases + 1))
if grep -q 'Footer stays' "$WORK/fx/README.md"; then
    echo "ok    missing END_MARKER did not truncate README.md"
else
    echo "FAIL  missing END_MARKER truncated README.md" >&2
    fail=$((fail + 1))
fi

# 5. --self-test exists, runs fast, and reports PASS (not catch-all stdout dump)
st_out=""
rc=0
st_out=$(bash "$REPO_ROOT/scripts/generate-recipe-table.sh" --self-test 2>&1) || rc=$?
cases=$((cases + 1))
if [ "$rc" -eq 0 ] && printf '%s\n' "$st_out" | grep -q 'generate-recipe-table self-test: PASS'; then
    echo "ok    generate-recipe-table.sh --self-test reports PASS"
else
    printf 'FAIL  generate-recipe-table.sh --self-test did not run self-test (rc %d)\n' "$rc" >&2
    fail=$((fail + 1))
fi

# 5b. Unknown CLI flag MUST be refused (rc 2), not silently dump table
setup_fixture "$WORK/fx"
rc=0
bash "$WORK/fx/scripts/generate-recipe-table.sh" --bogus >/dev/null 2>&1 || rc=$?
check_rc "MUST-REFUSE: unknown CLI flag" 2 "$rc"

# 6. Full repo --check passes within strict 5-second budget (baseline was ~42s)
start_ns=$(date +%s%N)
rc=0
bash "$REPO_ROOT/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
end_ns=$(date +%s%N)
elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))
check_rc "full repo: --check exits 0" 0 "$rc"
cases=$((cases + 1))
if [ "$elapsed_ms" -le 5000 ]; then
    printf 'ok    full repo: --check completed in %dms (budget <= 5000ms)\n' "$elapsed_ms"
else
    printf 'FAIL  full repo: --check took %dms (exceeds 5000ms budget)\n' "$elapsed_ms" >&2
    fail=$((fail + 1))
fi

printf 'test_generate_recipe_table: %d case(s) run, %d failed\n' "$cases" "$fail"
[ "$fail" -eq 0 ]
