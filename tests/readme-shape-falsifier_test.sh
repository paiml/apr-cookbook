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
trap '[ -n "${work:?}" ] && [ "${work:?}" != "/" ] && rm -rf "${work:?}"' EXIT INT TERM

cases=0
failed=0

pass() {
    cases=$((cases + 1))
    echo "ok    $1"
}

fail() {
    cases=$((cases + 1))
    failed=$((failed + 1))
    echo "FAIL  $1: $2" >&2
}

# 1. Valid committed README.md passes all 6 invariants in tests/readme-shape-falsifier.sh (exit 0).
if sh "$FALSIFIER" >"$work/live.out" 2>"$work/live.err"; then
    pass "live README.md passes tests/readme-shape-falsifier.sh (exit 0)"
else
    rc=$?
    fail "live README.md passes tests/readme-shape-falsifier.sh" "exit $rc stderr=$(cat "$work/live.err")"
fi

# 2. Malformed README.md (missing kind:) fails non-zero AND emits explicit FAIL diagnostic to stderr.
mkdir -p "$work/badrepo"
ln -s "$ROOT/contracts" "$work/badrepo/contracts"
ln -s "$ROOT/Cargo.toml" "$work/badrepo/Cargo.toml"
ln -s "$ROOT/src" "$work/badrepo/src"
grep -v '^kind:' "$ROOT/README.md" >"$work/badrepo/README.md"
(cd "$work/badrepo" && sh "$FALSIFIER") >"$work/bad.out" 2>"$work/bad.err"
bad_rc=$?
if [ "$bad_rc" -ne 0 ] && [ -s "$work/bad.err" ] && grep -q 'FAIL' "$work/bad.err"; then
    pass "malformed README.md exits non-zero ($bad_rc) with FAIL on stderr"
else
    fail "malformed README.md exits non-zero with FAIL on stderr" "rc=$bad_rc stderr_bytes=$(wc -c <"$work/bad.err")"
fi

# 3. Missing pv-readme exits 2 with explicit stderr (reproduces the ws-burst-* LAB runner failure).
mkdir -p "$work/emptybin"
PATH="$work/emptybin" /bin/sh "$FALSIFIER" >"$work/miss.out" 2>"$work/miss.err"
miss_rc=$?
if [ "$miss_rc" -eq 2 ] && grep -q 'pv-readme is not installed' "$work/miss.err"; then
    pass "missing pv-readme exits 2 with explicit stderr"
else
    fail "missing pv-readme exits 2 with explicit stderr" "rc=$miss_rc stderr=$(cat "$work/miss.err")"
fi

# 4. Self-hosted LAB workflow pins intel clean-room runner (pv-readme + bashrs) and invokes make gate.
if grep -Eq '^[[:space:]]*runs-on:.*clean-room.*intel|^[[:space:]]*runs-on:.*intel.*clean-room' "$WORKFLOW" && \
   grep -Eq '^[[:space:]]*run:[[:space:]]*make gate[[:space:]]*$' "$WORKFLOW"; then
    pass "readme-shape-lab.yml pins intel clean-room runner and invokes make gate"
else
    fail "readme-shape-lab.yml pins intel clean-room runner and invokes make gate" "missing intel label or make gate in $WORKFLOW"
fi

echo "readme-shape-falsifier_test: $cases case(s) run, $failed failed"
[ "$cases" -eq 4 ] || {
    echo "NO-GO readme-shape-falsifier_test: ran $cases case(s), want 4" >&2
    exit 2
}
[ "$failed" -eq 0 ]
