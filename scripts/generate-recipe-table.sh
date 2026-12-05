#!/usr/bin/env bash
# generate-recipe-table.sh — Deterministic recipe table for README.md
# Run from repo root. Parses Cargo.toml + source files to produce a markdown
# table of all examples with device-tier tags.
#
# Batched device scan: runs 7 grep -lE passes across all example sources and
# renders the table in a single awk pass (instead of ~12 forks per example),
# preserving byte-for-byte identical output with strict fail-closed checks.
#
# Usage:
#   ./scripts/generate-recipe-table.sh              # print table to stdout
#   ./scripts/generate-recipe-table.sh --check      # exit 1 if README is stale
#   ./scripts/generate-recipe-table.sh --update     # rewrite README in-place
#   ./scripts/generate-recipe-table.sh --self-test  # verify failure modes
#
# Exit codes:
#   0 — ok / up to date / self-test pass
#   1 — README drift, missing marker, or missing example source file
#   2 — usage error or vacuous Cargo.toml (0 examples)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
README="$REPO_ROOT/README.md"
CARGO="$REPO_ROOT/Cargo.toml"

START_MARKER="<!-- RECIPE-TABLE-START -->"
END_MARKER="<!-- RECIPE-TABLE-END -->"

TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
[ -n "$TMP_BASE" ] || TMP_BASE=/tmp

safe_rm_dir() {
    local target="$1"
    if [ -n "$target" ] && [ "$target" != "/" ] && [ -d "$target" ]; then
        case "$target" in
            "${TMP_BASE}"/recipe-table.*) rm -rf -- "$target" ;;
            *) echo "REFUSED: rm outside temp dir: $target" >&2; return 2 ;;
        esac
    fi
}

# ---------------------------------------------------------------------------
# 1. Extract examples from Cargo.toml: name + path (deterministic sort)
# ---------------------------------------------------------------------------
extract_examples() {
    awk -F'"' '
    /^\[\[example\]\]/ { in_ex=1; name=""; path=""; next }
    in_ex && /^name/ { name=$2 }
    in_ex && /^path/ { path=$2 }
    in_ex && name != "" && path != "" { print name "\t" path; in_ex=0 }
    /^\[/ && !/^\[\[example\]\]/ { in_ex=0 }
    ' "$CARGO" | LC_ALL=C sort -t$'\t' -k2,2 -k1,1
}

# ---------------------------------------------------------------------------
# 2. Generate table via 7 batched grep passes + 1 awk render pass
# ---------------------------------------------------------------------------
build_full_block() {
    local work="$1"
    local examples_tsv="$work/examples.tsv"
    local paths_nul="$work/paths.nul"
    local hits_tsv="$work/hits.tsv"
    local table_file="$work/table.md"

    if [ ! -f "$CARGO" ]; then
        echo "ERROR: Cargo.toml not found at $CARGO" >&2
        return 2
    fi

    extract_examples > "$examples_tsv"
    if [ ! -s "$examples_tsv" ]; then
        echo "REFUSED: 0 [[example]] entries found in $CARGO (anti-vacuity)" >&2
        return 2
    fi

    # Verify every declared example source exists on disk (refuse rather than guess cpu)
    local missing=0 name path
    : > "$paths_nul"
    while IFS=$'\t' read -r name path; do
        if [ ! -f "$REPO_ROOT/$path" ]; then
            printf 'ERROR: example `%s` source file missing: %s\n' "$name" "$path" >&2
            missing=$((missing + 1))
        else
            printf '%s\0' "$path" >> "$paths_nul"
        fi
    done < "$examples_tsv"

    if [ "$missing" -gt 0 ]; then
        printf 'ERROR: %d example source file(s) missing; refusing to guess device badges\n' "$missing" >&2
        return 1
    fi

    # Run 7 batched grep -lE passes from REPO_ROOT (exact same ERE patterns as before)
    : > "$hits_tsv"
    run_tag_grep() {
        local tag="$1" pattern="$2"
        (
            cd "$REPO_ROOT"
            xargs -0 -r grep -lE -- "$pattern" < "$paths_nul" 2>/dev/null || true
        ) | awk -v t="$tag" '{ print t "\t" $0 }' >> "$hits_tsv"
    }

    run_tag_grep x86_64      'target_arch.*x86_64|is_x86_feature_detected|avx2|avx512|sse4\b|vnni|AVX'
    run_tag_grep aarch64     'target_arch.*aarch64|neon\b|NEON'
    run_tag_grep cuda        'cuda\b|CUDA|\.ptx\b|PTX\b|nvidia|NVIDIA|CudaDevice'
    run_tag_grep wgpu        'wgpu\b|WebGPU|webgpu|Vulkan|vulkan|VkDevice'
    run_tag_grep wasm        'wasm_bindgen|wasm32|target_arch.*wasm|WasmModel|wasm-pack'
    run_tag_grep distributed 'repartir|ring_allreduce|gossip_protocol|pipeline_parallel|model_sharding'
    run_tag_grep serverless  'aws.*lambda|Lambda.*handler|serverless|cold_start|edge_function'

    # Render complete table in one awk pass
    awk -F'\t' '
    BEGIN {
        badge["cpu"]         = "![cpu](https://img.shields.io/badge/-cpu-lightgrey)"
        badge["x86_64"]      = "![x86_64](https://img.shields.io/badge/-x86__64-blue)"
        badge["aarch64"]     = "![aarch64](https://img.shields.io/badge/-aarch64-blue)"
        badge["cuda"]        = "![cuda](https://img.shields.io/badge/-cuda-76b900)"
        badge["wgpu"]        = "![wgpu](https://img.shields.io/badge/-wgpu-green)"
        badge["wasm"]        = "![wasm](https://img.shields.io/badge/-wasm-purple)"
        badge["distributed"] = "![distributed](https://img.shields.io/badge/-distributed-red)"
        badge["serverless"]  = "![serverless](https://img.shields.io/badge/-serverless-yellow)"
        print "| # | Example | Category | Devices | Build |"
        print "|--:|---------|----------|---------|:-----:|"
        count = 0
    }
    NR == FNR {
        hit[$1 SUBSEP $2] = 1
        next
    }
    {
        count++
        name = $1
        path = $2
        cat = path
        sub(/^examples\//, "", cat)
        sub(/\/.*$/, "", cat)

        badges = ""
        if (("x86_64" SUBSEP path) in hit)      badges = (badges == "" ? badge["x86_64"]      : badges " " badge["x86_64"])
        if (("aarch64" SUBSEP path) in hit)     badges = (badges == "" ? badge["aarch64"]     : badges " " badge["aarch64"])
        if (("cuda" SUBSEP path) in hit)        badges = (badges == "" ? badge["cuda"]        : badges " " badge["cuda"])
        if (("wgpu" SUBSEP path) in hit)        badges = (badges == "" ? badge["wgpu"]        : badges " " badge["wgpu"])
        if ((("wasm" SUBSEP path) in hit) || cat == "wasm") \
                                                badges = (badges == "" ? badge["wasm"]        : badges " " badge["wasm"])
        if ((("distributed" SUBSEP path) in hit) || cat == "distributed") \
                                                badges = (badges == "" ? badge["distributed"] : badges " " badge["distributed"])
        if ((("serverless" SUBSEP path) in hit) || cat == "serverless") \
                                                badges = (badges == "" ? badge["serverless"]  : badges " " badge["serverless"])
        if (badges == "")                       badges = badge["cpu"]

        printf "| %d | `%s` | %s | %s | ✅ |\n", count, name, cat, badges
    }
    ' "$hits_tsv" "$examples_tsv" > "$table_file"

    TOTAL=$(wc -l < "$examples_tsv" | tr -d ' ')
    {
        printf '%s\n' "$START_MARKER"
        printf '<!-- Auto-generated by scripts/generate-recipe-table.sh — do not edit manually -->\n'
        printf '<!-- Re-generate: ./scripts/generate-recipe-table.sh --update -->\n'
        printf '<!-- CI validates: recipe-table workflow ensures this table matches source -->\n'
        printf '\n'
        printf '**%s recipes** | Build: [![CI](https://github.com/paiml/apr-cookbook/actions/workflows/ci.yml/badge.svg)](https://github.com/paiml/apr-cookbook/actions/workflows/ci.yml)\n' "$TOTAL"
        printf '\n'
        printf '<details>\n'
        printf '<summary>Full recipe table (click to expand)</summary>\n'
        printf '\n'
        cat "$table_file"
        printf '\n'
        printf '</details>\n'
        printf '%s\n' "$END_MARKER"
    } > "$work/full_block.md"
}

check_markers() {
    if [ ! -f "$README" ]; then
        echo "ERROR: README.md not found at $README" >&2
        return 1
    fi
    local start_line end_line
    start_line=$(grep -nF "$START_MARKER" "$README" | head -n 1 | cut -d: -f1 || true)
    end_line=$(grep -nF "$END_MARKER" "$README" | head -n 1 | cut -d: -f1 || true)
    if [ -z "$start_line" ]; then
        echo "ERROR: $START_MARKER not found in README.md" >&2
        return 1
    fi
    if [ -z "$end_line" ]; then
        echo "ERROR: $END_MARKER not found in README.md" >&2
        return 1
    fi
    if [ "$end_line" -le "$start_line" ]; then
        echo "ERROR: $END_MARKER appears before $START_MARKER in README.md" >&2
        return 1
    fi
    return 0
}

# ---------------------------------------------------------------------------
# 3. Self-test (verifies failure modes against known-bad fixture data)
# ---------------------------------------------------------------------------
self_test() {
    local t bad=0 rc
    t="$(mktemp -d "${TMP_BASE}/recipe-table.st.XXXXXX")"
    case "$t" in
        "${TMP_BASE}"/recipe-table.st.*) ;;
        *) echo "REFUSED: unexpected mktemp path: $t" >&2; return 2 ;;
    esac
    row() {
        if [ "$2" -eq "$3" ]; then
            echo "ok    $1"
        else
            echo "FAIL  $1 (got rc $3, want $2)" >&2
            bad=$((bad + 1))
        fi
    }
    mk_fx() {
        local d="$1"
        safe_rm_dir "$d"
        mkdir -p "$d/scripts" "$d/examples/creation" "$d/examples/gpu"
        cp "$0" "$d/scripts/generate-recipe-table.sh"
        cat > "$d/Cargo.toml" <<'TOML'
[package]
name = "st"
version = "0.1.0"

[[example]]
name = "ex_cpu"
path = "examples/creation/ex_cpu.rs"

[[example]]
name = "ex_cuda"
path = "examples/gpu/ex_cuda.rs"
TOML
        printf 'fn main() {}\n' > "$d/examples/creation/ex_cpu.rs"
        printf '// CudaDevice\nfn main() {}\n' > "$d/examples/gpu/ex_cuda.rs"
        printf '# Demo\n%s\nold\n%s\nfooter\n' "$START_MARKER" "$END_MARKER" > "$d/README.md"
    }

    mk_fx "$t/fx"
    rc=0; bash "$t/fx/scripts/generate-recipe-table.sh" --update >/dev/null 2>&1 || rc=$?
    row "clean fixture --update passes" 0 "$rc"

    rc=0; bash "$t/fx/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
    row "clean fixture --check passes" 0 "$rc"

    rm -f "$t/fx/examples/creation/ex_cpu.rs"
    rc=0; bash "$t/fx/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
    row "MUST-RED: missing example source file refused" 1 "$rc"

    mk_fx "$t/fx"
    printf '[package]\nname = "empty"\n' > "$t/fx/Cargo.toml"
    rc=0; bash "$t/fx/scripts/generate-recipe-table.sh" --check >/dev/null 2>&1 || rc=$?
    row "MUST-REFUSE: zero examples in Cargo.toml (anti-vacuity)" 2 "$rc"

    mk_fx "$t/fx"
    printf '# Demo\n%s\nfooter\n' "$START_MARKER" > "$t/fx/README.md"
    rc=0; bash "$t/fx/scripts/generate-recipe-table.sh" --update >/dev/null 2>&1 || rc=$?
    row "MUST-RED: missing END_MARKER rejected on --update" 1 "$rc"

    mk_fx "$t/fx"
    rc=0; bash "$t/fx/scripts/generate-recipe-table.sh" --unknown >/dev/null 2>&1 || rc=$?
    row "MUST-REFUSE: unknown CLI flag" 2 "$rc"

    safe_rm_dir "$t"
    echo "generate-recipe-table self-test: $([ "$bad" -eq 0 ] && echo PASS || echo FAIL) ($bad failed)"
    [ "$bad" -eq 0 ]
}

# ---------------------------------------------------------------------------
# 4. Main: generate / check / update / self-test
# ---------------------------------------------------------------------------
MODE="${1:-}"
if [ "$#" -gt 1 ]; then
    echo "usage: $0 [--check | --update | --self-test]" >&2
    exit 2
fi

case "$MODE" in
    --self-test)
        self_test
        exit $?
        ;;
    ""|--check|--update) ;;
    *)
        echo "ERROR: unknown argument: $MODE" >&2
        echo "usage: $0 [--check | --update | --self-test]" >&2
        exit 2
        ;;
esac

WORK="$(mktemp -d "${TMP_BASE}/recipe-table.run.XXXXXX")"
case "$WORK" in
    "${TMP_BASE}"/recipe-table.run.*) ;;
    *) echo "REFUSED: unexpected mktemp path: $WORK" >&2; exit 2 ;;
esac
trap 'safe_rm_dir "$WORK"' EXIT

TOTAL=0
build_full_block "$WORK"
BLOCK_FILE="$WORK/full_block.md"

case "$MODE" in
    --check)
        check_markers
        sed -n "/$START_MARKER/,/$END_MARKER/p" "$README" > "$WORK/current.md"
        if cmp -s "$WORK/current.md" "$BLOCK_FILE"; then
            echo "OK: Recipe table is up to date ($TOTAL recipes)"
            exit 0
        else
            echo "STALE: Recipe table in README.md does not match source."
            echo "Run: ./scripts/generate-recipe-table.sh --update"
            diff "$WORK/current.md" "$BLOCK_FILE" || true
            exit 1
        fi
        ;;
    --update)
        check_markers
        awk -v start="$START_MARKER" -v end="$END_MARKER" -v block_file="$BLOCK_FILE" '
            BEGIN {
                printing=1
                while ((getline line < block_file) > 0) {
                    block = (block == "" ? line : block "\n" line)
                }
                close(block_file)
            }
            $0 ~ start { printing=0; print block; next }
            $0 ~ end { printing=1; next }
            printing!=0 { print }
        ' "$README" > "$WORK/README.tmp"
        mv "$WORK/README.tmp" "$README"
        echo "Updated README.md with $TOTAL recipes"
        ;;
    "")
        cat "$BLOCK_FILE"
        ;;
esac
