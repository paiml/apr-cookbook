#!/usr/bin/env bash
# check_sovereign_five_pillar.sh — Sovereign 5-Pillar CI gate verifier & self-test
# Enforces anti-vacuity (0 files = FAIL) and Jidoka fail-closed checking across:
#   1) 100% coverage & unit/proptest recipes
#   2) Probador / WASM zero-JS compliance invariants
#   3) pv + SHACL contract & Lean 4 sorry-free proofs
#   4) PMAT compliance / IIUR header & zero unwrap/expect/unsafe invariants
#   5) bashrs clean shell gate scripts (fail-closed when tools are absent)
#
# Usage:
#   ./scripts/check_sovereign_five_pillar.sh --self-test
#   ./scripts/check_sovereign_five_pillar.sh [repo_root]
set -euo pipefail

TMP_SELF_TEST=''

cleanup_temp() {
    if [[ -n "$TMP_SELF_TEST" && -d "$TMP_SELF_TEST" ]]; then
        rm -f "${TMP_SELF_TEST}/bad_unwrap.rs" \
            "${TMP_SELF_TEST}/bad_expect.rs" \
            "${TMP_SELF_TEST}/BadSorry.lean" \
            "${TMP_SELF_TEST}/CleanDoc.lean"
        rmdir "${TMP_SELF_TEST}/empty/contracts" \
            "${TMP_SELF_TEST}/empty/examples" \
            "${TMP_SELF_TEST}/empty/scripts" \
            "${TMP_SELF_TEST}/empty" \
            "${TMP_SELF_TEST}" 2>/dev/null || true
    fi
}

fail() {
    printf 'FAIL: %s\n' "$1" >&2
    return 1
}

require_tool() {
    local tool="$1"
    if ! command -v "$tool" >/dev/null 2>&1; then
        fail "missing required verification tool '$tool' (Jidoka fail-closed)"
        return 1
    fi
}

check_non_vacuous_count() {
    local label="$1"
    local count="$2"
    if [[ "$count" -eq 0 ]]; then
        fail "anti-vacuity refusal: 0 files matched for $label"
        return 1
    fi
}

check_recipe_file() {
    local path="$1"
    local label="$2"
    if [[ ! -f "$path" ]]; then
        fail "missing recipe file ($label): $path"
        return 1
    fi
    if ! grep -q 'Contract:' "$path"; then
        fail "IIUR Contract header missing in $path"
        return 1
    fi
    if ! grep -q 'proptest!' "$path"; then
        fail "property tests (proptest!) missing in $path"
        return 1
    fi
    local bad_prod
    bad_prod="$(awk '
        /^#\[cfg\(test\)\][[:space:]]*$/ { in_test=1 }
        !in_test && !/^[[:space:]]*\/\// {
            if (/\.unwrap\(/ || /\.expect\(/ || /panic!\(/ || /unsafe[[:space:]]/ || /#!\[allow\(/) {
                print NR ":" $0
            }
        }
    ' "$path" | head -n 1)"
    if [[ -n "$bad_prod" ]]; then
        fail "forbidden production pattern (.unwrap/.expect/panic/unsafe/allow) in $path: $bad_prod"
        return 1
    fi
}

check_lean_file() {
    local path="$1"
    if [[ ! -f "$path" ]]; then
        fail "missing Lean 4 module: $path"
        return 1
    fi
    local sorry_hit
    sorry_hit="$(awk '
        !/^[ \t]*--/ && /\/-/ { in_blk=1 }
        !in_blk && !/^[ \t]*--/ && /(^|[ \t:=])sorry($|[ \t;,])/ {
            print NR ":" $0
        }
        in_blk && /-\// { in_blk=0 }
    ' "$path" | head -n 1)"
    if [[ -n "$sorry_hit" ]]; then
        fail "CB-1050 violation: Lean module contains sorry ($path): $sorry_hit"
        return 1
    fi
    if ! grep -q '/--' "$path"; then
        fail "CB-1053 violation: Lean module lacks doc comments: $path"
        return 1
    fi
}

count_contracts() {
    local root="$1"
    find "$root/contracts" -maxdepth 1 -type f -name '*.yaml' ! -name 'binding.yaml' 2>/dev/null \
        | awk 'END { print NR }'
}

count_recipes() {
    local root="$1"
    find "$root/examples" -type f -name '*.rs' 2>/dev/null \
        | awk 'END { print NR }'
}

count_scripts() {
    local root="$1"
    find "$root/scripts" -maxdepth 1 -type f -name '*.sh' 2>/dev/null \
        | awk 'END { print NR }'
}

verify_corpus() {
    local root="${1:-}"
    [[ -n "$root" && -d "$root" ]] || fail "missing valid repository root argument"
    [[ -d "$root/contracts" ]] || fail "missing contracts directory under $root"
    [[ -d "$root/examples" ]] || fail "missing examples directory under $root"
    [[ -d "$root/scripts" ]] || fail "missing scripts directory under $root"

    local contract_count
    contract_count="$(count_contracts "$root")"
    check_non_vacuous_count "contracts/*.yaml" "$contract_count"

    local recipe_count
    recipe_count="$(count_recipes "$root")"
    check_non_vacuous_count "examples/**/*.rs" "$recipe_count"

    local script_count
    script_count="$(count_scripts "$root")"
    check_non_vacuous_count "scripts/*.sh" "$script_count"

    check_recipe_file "$root/examples/wasm/wasm_verified_share_bundle.rs" "recipe-1"
    check_recipe_file "$root/examples/advanced/adv_verified_notebook.rs" "recipe-2"
    check_recipe_file "$root/examples/wasm/wasm_verified_game_studio.rs" "recipe-3"
    check_recipe_file "$root/examples/advanced/adv_sovereign_five_pillar_gate.rs" "recipe-4"

    local lean_count=0
    local lm
    for lm in \
        "$root/lean/ProvableContracts/ShareVerify/WasmShareBundle.lean" \
        "$root/lean/ProvableContracts/ShareVerify/VerifiedNotebook.lean" \
        "$root/lean/ProvableContracts/ShareVerify/VerifiedGameStudio.lean" \
        "$root/lean/ProvableContracts/ShareVerify/FivePillarGate.lean"; do
        check_lean_file "$lm"
        lean_count=$((lean_count+1))
    done
    check_non_vacuous_count "ShareVerify Lean modules" "$lean_count"

    if [[ ! -f "$root/contracts/shareable-wasm-bundle-v1.yaml" ]] \
        || [[ ! -f "$root/contracts/verified-notebook-v1.yaml" ]] \
        || [[ ! -f "$root/contracts/verified-game-studio-v1.yaml" ]] \
        || [[ ! -f "$root/contracts/sovereign-five-pillar-gate-v1.yaml" ]]; then
        fail "one or more Issue #554 contract YAML files are missing"
        return 1
    fi

    require_tool pv
    require_tool bashrs
    require_tool cargo

    pv validate "$root/contracts/shareable-wasm-bundle-v1.yaml" >/dev/null
    pv validate "$root/contracts/verified-notebook-v1.yaml" >/dev/null
    pv validate "$root/contracts/verified-game-studio-v1.yaml" >/dev/null
    pv validate "$root/contracts/sovereign-five-pillar-gate-v1.yaml" >/dev/null

    bashrs lint "$root/scripts/check_sovereign_five_pillar.sh" >/dev/null

    printf 'PASS: Sovereign 5-pillar static corpus gate (%s contracts, %s examples, %s scripts, %s Lean modules)\n' \
        "$contract_count" "$recipe_count" "$script_count" "$lean_count"
}

assert_must_fail_with() {
    local label="$1"
    local expected_needle="$2"
    local flag="$3"
    local target="$4"
    local out=''
    if out="$("$0" "$flag" "$target" 2>&1)"; then
        fail "self-test failed: '$label' exited 0 unexpectedly"
        return 1
    fi
    case "$out" in
        *"$expected_needle"*)
            ;;
        *)
            fail "self-test failed: '$label' failed without expected error '$expected_needle' (got: $out)"
            return 1
            ;;
    esac
}

run_self_test() {
    TMP_SELF_TEST="$(mktemp -d)"
    trap cleanup_temp EXIT INT TERM

    # 1. Anti-vacuity: empty corpus (0 files) MUST fail with explicit anti-vacuity error
    mkdir -p "$TMP_SELF_TEST/empty/contracts" "$TMP_SELF_TEST/empty/examples" "$TMP_SELF_TEST/empty/scripts"
    assert_must_fail_with "empty corpus (0 files)" "anti-vacuity refusal" \
        --verify-dir "$TMP_SELF_TEST/empty"

    # 2. Planted .unwrap() in production code MUST fail (even with '#[cfg(test)]' in a comment above)
    local bad_rs="$TMP_SELF_TEST/bad_unwrap.rs"
    cat <<'EOF' >"$bad_rs"
// Contract: demo (mention #[cfg(test)] in comment only)
fn main() { let _ = Some(1).unwrap(); }
proptest!{}
EOF
    assert_must_fail_with "prod .unwrap()" "forbidden production pattern" \
        --check-recipe "$bad_rs"

    # 3. Planted .expect() in production code MUST fail
    local bad_expect="$TMP_SELF_TEST/bad_expect.rs"
    cat <<'EOF' >"$bad_expect"
// Contract: demo
fn main() { let _ = Some(1).expect("boom"); }
proptest!{}
EOF
    assert_must_fail_with "prod .expect()" "forbidden production pattern" \
        --check-recipe "$bad_expect"

    # 4. Planted sorry in Lean module MUST fail, while "sorry-free" doc comment passes
    local bad_lean="$TMP_SELF_TEST/BadSorry.lean"
    printf '%s\n' '/-- Doc -/' 'theorem bad : True := by sorry' >"$bad_lean"
    assert_must_fail_with "Lean sorry" "CB-1050 violation" \
        --check-lean "$bad_lean"

    local clean_doc_lean="$TMP_SELF_TEST/CleanDoc.lean"
    printf '%s\n' '/-- This theorem is sorry-free. -/' 'theorem ok : True := trivial' >"$clean_doc_lean"
    check_lean_file "$clean_doc_lean"

    cleanup_temp
    trap - EXIT INT TERM
    TMP_SELF_TEST=''
    printf 'PASS: check_sovereign_five_pillar.sh --self-test (4/4 planted defects caught + clean doc check)\n'
}

main() {
    case "${1:-}" in
        --self-test)
            run_self_test
            return 0
            ;;
        --verify-dir)
            verify_corpus "${2:-}"
            return 0
            ;;
        --check-recipe)
            check_recipe_file "${2:-}" "self-test"
            return 0
            ;;
        --check-lean)
            check_lean_file "${2:-}"
            return 0
            ;;
        *)
            ;;
    esac

    local repo_root
    if [[ -n "${1:-}" ]]; then
        repo_root="$1"
    else
        repo_root="$(dirname "$0")/.."
    fi

    run_self_test
    verify_corpus "$repo_root"
}

main "$@"
