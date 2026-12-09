#!/bin/sh
# readme-shape-falsifier_test.sh — POSIX /bin/sh falsifier test for tests/readme-shape-falsifier.sh
# and its LAB workflow wiring (DEVOPS-LOOP-001-20261209-01).
set -u

ROOT=$(pwd)
FALSIFIER="$ROOT/tests/readme-shape-falsifier.sh"
WORKFLOW="$ROOT/.github/workflows/readme-shape-lab.yml"

[ -f "$FALSIFIER" ] && [ -f "$ROOT/README.md" ] && [ -f "$ROOT/contracts/readme-root.yaml" ] && [ -f "$WORKFLOW" ] || {
    echo "NO-GO readme-shape-falsifier_test: run from repository root" >&2
    exit 2
}

work=$(mktemp -d) || exit 2
[ -n "$work" ] && [ -d "$work" ] && [ "$work" != "/" ] || exit 2
cleanup() { [ -n "${work:?}" ] && [ "${work:?}" != "/" ] && rm -rf "${work:?}"; }
trap 'cleanup' EXIT
trap 'cleanup; exit 130' INT TERM

cases=0
failed=0
pass() { cases=$((cases + 1)); echo "ok    $1"; }
fail() { cases=$((cases + 1)); failed=$((failed + 1)); echo "FAIL  $1: $2" >&2; }

# 1. Valid committed README.md passes all 6 invariants in tests/readme-shape-falsifier.sh (exit 0).
if sh "$FALSIFIER" >"$work/live.out" 2>"$work/live.err"; then
    pass "live README.md passes tests/readme-shape-falsifier.sh (exit 0)"
else
    fail "live README.md passes tests/readme-shape-falsifier.sh" "exit $? stderr=$(cat "$work/live.err")"
fi

# 2. Malformed README.md (kind: removed, non-vacuous plant) fails non-zero with exact case FAIL on stderr.
mkdir -p "$work/badrepo"
ln -s "$ROOT/contracts" "$work/badrepo/contracts"
ln -s "$ROOT/Cargo.toml" "$work/badrepo/Cargo.toml"
ln -s "$ROOT/src" "$work/badrepo/src"
grep -v '^kind:' "$ROOT/README.md" >"$work/badrepo/README.md"
if cmp -s "$ROOT/README.md" "$work/badrepo/README.md"; then
    fail "malformed README.md fixture differs from live README" "kind: strip changed nothing"
else
    (cd "$work/badrepo" && sh "$FALSIFIER") >"$work/bad.out" 2>"$work/bad.err"
    bad_rc=$?
    if [ "$bad_rc" -ne 0 ] && grep -q 'FAIL  the committed README.md conforms' "$work/bad.err"; then
        pass "malformed README.md exits non-zero ($bad_rc) with committed-README FAIL on stderr"
    else
        fail "malformed README.md exits non-zero with FAIL on stderr" "rc=$bad_rc stderr=$(cat "$work/bad.err")"
    fi
fi

# 3. Needle-mismatch branch (lines 35-36 of falsifier) also routes FAIL diagnostic to stderr.
mkdir -p "$work/stubbin"
cat >"$work/stubbin/pv-readme" <<'STUB'
#!/bin/sh
case "$*" in *unrun.md*) echo "unrelated error"; exit 1 ;; *README.md*|*text.md*) exit 0 ;; *) exit 1 ;; esac
STUB
chmod +x "$work/stubbin/pv-readme"
PATH="$work/stubbin:$PATH" sh "$FALSIFIER" >"$work/ndl.out" 2>"$work/ndl.err"
ndl_rc=$?
if [ "$ndl_rc" -ne 0 ] && grep -q "does not name 'readme:verifiedCommand unresolved" "$work/ndl.err"; then
    pass "needle-mismatch branch exits non-zero ($ndl_rc) with FAIL diagnostic on stderr"
else
    fail "needle-mismatch branch exits non-zero with FAIL on stderr" "rc=$ndl_rc stderr=$(cat "$work/ndl.err")"
fi

# 4. Missing pv-readme exits 2 with explicit stderr (command -v pv-readme is the falsifier's first check).
mkdir -p "$work/emptybin"
PATH="$work/emptybin" /bin/sh "$FALSIFIER" >"$work/miss.out" 2>"$work/miss.err"
miss_rc=$?
if [ "$miss_rc" -eq 2 ] && grep -q 'pv-readme is not installed' "$work/miss.err"; then
    pass "missing pv-readme exits 2 with explicit stderr"
else
    fail "missing pv-readme exits 2 with explicit stderr" "rc=$miss_rc stderr=$(cat "$work/miss.err")"
fi

# 5. LAB workflow pins intel+clean-room, invokes make gate, and stays LAB-only (no PR/merge_group triggers).
if grep -Eq '^[[:space:]]*runs-on:.*clean-room.*intel|^[[:space:]]*runs-on:.*intel.*clean-room' "$WORKFLOW" && \
   grep -Eq '^[[:space:]]*run:[[:space:]]*make gate[[:space:]]*$' "$WORKFLOW" && \
   grep -Eq '^[[:space:]]*schedule:' "$WORKFLOW" && \
   grep -Eq '^[[:space:]]*workflow_dispatch:' "$WORKFLOW" && \
   ! grep -Eq '^[[:space:]]*(pull_request|pull_request_target|merge_group):' "$WORKFLOW"; then
    pass "readme-shape-lab.yml pins intel clean-room, invokes make gate, and stays LAB-only"
else
    fail "readme-shape-lab.yml LAB-only + intel + make gate check" "workflow contract violated in $WORKFLOW"
fi

echo "readme-shape-falsifier_test: $cases case(s) run, $failed failed"
[ "$cases" -eq 5 ] || { echo "NO-GO readme-shape-falsifier_test: ran $cases case(s), want 5" >&2; exit 2; }
[ "$failed" -eq 0 ]
