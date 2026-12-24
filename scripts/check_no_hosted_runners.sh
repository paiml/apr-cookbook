#!/usr/bin/env bash
# check_no_hosted_runners.sh -- no workflow job may run on a GitHub-hosted runner (#441).
#
# Fleet rule (operator, 2026-09-10): no hosted GitHub runners. A hosted runner also holds no
# models and no GPU, so it can never run a model-taking recipe.
#
# The jobs not yet migrated are listed in .github/hosted-runner-baseline.txt as
# "<workflow file> <job id>". That list is a RATCHET:
#   - a hosted job NOT in the baseline -> FAIL (a new one was added)
#   - a baseline row whose job is no longer hosted -> FAIL (stale: delete the row, so the
#     list only ever shrinks and cannot hide a future regression under an old name)
# The goal is an empty baseline.
#
# "Hosted" means a runs-on label naming a GitHub-hosted image: ubuntu-*, windows-*, macos-*.
# PARSER (#470): yq v4 (mikefarah, go-yaml v3, pinned v4.52.2) + jq rules; pure bash.
#
# BLIND SPOT, by construction: a job that is a `uses:` call to another repo's reusable
# workflow has no local runs-on, so its runner is decided in that repo. The FOUR this repo
# calls, checked by hand on 2026-09-23/24:
#   ci.yml         paiml/.github sovereign-ci.yml@581d492c   runs_on input default self-hosted clean-room (re-checked 2026-12-07; 0 secrets.* refs)
#   pr-gate.yml    paiml/.github pr-gate.yml@main            [self-hosted, Linux, X64, clean-room, intel]
#                  (branch-pinned: it can move under this note -- pin it by sha)
#   unified-gate-advisory.yml  paiml/.github unified-gate.yml@b6c24635   self-hosted clean-room / gpu
#   release.yml    paiml/.github unified-gate.yml@b89bc3c4   (read 2026-12-24; labels are fixed there)
#                  lint-gate, cpu-gates, gate: self-hosted clean-room. gpu-gates: a self-hosted gpu
#                  runner, only when repo is aprender, so skipped here. ubuntu-latest appears in
#                  fork-guard and gate for fork-head pull requests only; release.yml runs on tags.
# Re-check each when its pin moves.
#
# Usage: scripts/check_no_hosted_runners.sh [--self-test]
# Exit: 0 clean | 1 violation | 2 usage/ENV
set -euo pipefail

BASELINE=${HOSTED_BASELINE:-.github/hosted-runner-baseline.txt}
WF_DIR=${WF_DIR:-.github/workflows}
here=$(dirname "${BASH_SOURCE[0]}")
readonly JQ_HOSTED_RULES="$here/check_no_hosted_runners.jq"

refuse_file() { echo "FAIL  ${1##*/}: $2: refused, not read" >&2; }

scan_yaml() {
    local rc=0
    local awkp='{ sub(/\r$/, ""); match($0, /^[ \t]*/); ind = RLENGTH } blk >= 0 { if ($0 ~ /^[ \t]*$/ || ind > blk) next; blk = -1 } qt == "" && /^[ \t]*---([ \t]+[^ \t]|[^ \t-])/ { exit 1 } qt == "" && /^[ \t]*---/ { ndoc++; if (ndoc > 1) exit 2 } qt == "" && /^[ \t]*%TAG([ \t]|$)/ { exit 1 } qt != "" && /^---([ \t]|$)/ { exit 1 } { s = ""; n = length($0); i = 1; while (i <= n) { c = substr($0, i, 1); if (qt == "\"") { if (c == "\\" && i < n) { i += 2; continue }; if (c == "\"") { qt = ""; s = s "\001" }; i++; continue }; if (qt == q) { if (c == q) { if (substr($0, i + 1, 1) == q) { i += 2; continue }; qt = ""; s = s "\001" }; i++; continue }; if (c == "#" && (i == 1 || substr($0, i - 1, 1) ~ /[ \t]/)) break; if (substr($0, i, 3) == "${{") { k = index(substr($0, i + 3), "}}"); if (k > 0) { i += k + 4; continue } }; if ((c == "\"" || c == q) && s ~ /(^[ \t]*((-[ \t]+)*[-?][ \t]+)?|[[{,][ \t]*|:[ \t]+|[\001}\]][ \t]*:[ \t]*)(&[^ \t]+[ \t]+)?$/) { qt = c; i++; continue }; s = s c; i++ }; if (s ~ /(^|[?:[{,-])[ \t]*(&[^ \t]+[ \t]+)?!(!|<)/) exit 1; if (qt == "" && s ~ /^[ \t]*(-[ \t]+([^#: \t][^:#]*:[ \t]+)?|[^#: \t][^:#]*:[ \t]+)(&[^ \t]+[ \t]+)?[|>][0-9+-]*[ \t]*$/) { blk = ind; if (s ~ /^[ \t]*-[ \t]+[^#: \t][^:#]*:[ \t]+(&[^ \t]+[ \t]+)?[|>]/ && match(s, /^[ \t]*(-[ \t]+)+/)) blk = RLENGTH } }'
    if LC_ALL=C awk -v q="'" -v blk=-1 -v qt="" "$awkp" "$1"; then
        return 0
    else
        rc=$?
        if [ "$rc" -eq 2 ]; then refuse_file "$1" "more than one YAML document"; else refuse_file "$1" "disallowed tag, %TAG, or doc-marker content"; fi
        return 1
    fi
}

hosted_jobs() { # prints "<file> <job>" for every job whose runs-on names a hosted image
    local f fail=0 tmp readable yq_bad bool_bad
    local yq_chk='([.. | select(kind != "alias") | tag | select(. != "!!map" and . != "!!str" and . != "!!seq" and . != "!!bool" and . != "!!int" and . != "!!float" and . != "!!null")] | length) + ([.. | select(tag == "!!map") | keys | .[] | select(tag != "!!str")] | length) + ([.. | select(tag == "!!map") | select((keys | length) != (keys | unique | length))] | length) + (([.. | anchor | select(. != "")] + [.. | select(tag == "!!map") | keys | .[] | anchor | select(. != "")]) | length - (unique | length))'
    local bool_q="[.. | select(tag == \"!!bool\") | select(. != \"true\" and . != \"false\" and . != \"True\" and . != \"False\" and . != \"TRUE\" and . != \"FALSE\")] | length"
    local raw_re='\xC2\x85|\xE2\x80[\xA8\xA9]|\r(?!$)|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]'
    tmp=$(mktemp -d); trap 'rm -rf -- "${tmp:?}"' EXIT INT TERM
    while IFS= read -r f; do
        if LC_ALL=C grep -q -P "$raw_re" "$f"; then refuse_file "$f" "disallowed line-separator or control char"; fail=1; continue; fi
        if ! scan_yaml "$f"; then fail=1; continue; fi
        readable=1
        yq --yaml-fix-merge-anchor-to-spec=true -o json '.' "$f" > "$tmp/spec" 2> /dev/null || readable=0
        yq -o json '.' "$f" > "$tmp/plain" 2> /dev/null || readable=0
        if [ "$readable" = 0 ]; then refuse_file "$f" "not readable by yq"; fail=1; continue; fi
        yq "$yq_chk" "$f" > "$tmp/yqchk" 2> /dev/null || true
        yq "$bool_q" "$f" > "$tmp/boolchk" 2> /dev/null || true
        IFS= read -r yq_bad < "$tmp/yqchk" || yq_bad=""
        IFS= read -r bool_bad < "$tmp/boolchk" || bool_bad=""
        if [ "$yq_bad" != 0 ] || [ "$bool_bad" != 0 ]; then refuse_file "$f" "non-core tag, non-string key, or repeated key"; fail=1; continue; fi
        if ! cmp -s "$tmp/spec" "$tmp/plain"; then refuse_file "$f" "a YAML merge key (<<) decides the job"; fail=1; continue; fi
        if ! jq -r -s --arg file "${f##*/}" -f "$JQ_HOSTED_RULES" < "$tmp/spec"; then refuse_file "$f" "outside readable shape"; fail=1; fi
    done <<< "$WF_FILES"
    rm -rf -- "${tmp:?}"; [ -n "${ST_DIR:-}" ] || trap - EXIT INT TERM
    if [ "$fail" != 0 ]; then echo "FAIL  a workflow could not be parsed (see above): the gate never passes what it cannot parse" >&2; fi
    return "$fail"
}

check() {
    local actual new stale nwf WF_FILES ver tmp n
    if ! command -v yq > /dev/null 2>&1; then
        echo "ENV: yq missing" >&2; return 2
    fi
    ver=$(yq --version 2> /dev/null)
    if [[ "$ver" != *"version v4."* ]]; then
        echo "ENV: yq v4 (mikefarah) required" >&2; return 2
    fi
    if ! command -v jq > /dev/null 2>&1; then
        echo "ENV: jq missing" >&2; return 2
    fi
    if ! printf 'x\n' | grep -q -P '^x$' 2> /dev/null; then
        echo "ENV: grep -P required" >&2; return 2
    fi
    if [ ! -d "$WF_DIR" ]; then
        echo "ENV: workflow dir $WF_DIR does not exist" >&2; return 2
    fi
    WF_FILES=$(find "$WF_DIR" -maxdepth 1 \( -type f -o -type l \) \( -name '*.yml' -o -name '*.yaml' \) | sort)
    nwf=$(printf '%s\n' "$WF_FILES" | sed '/^$/d' | wc -l)
    if [ "$nwf" -eq 0 ]; then
        echo "REFUSED: no workflow files under $WF_DIR -- zero files is broken wiring, not a clean pool"
        return 2
    fi
    actual=$(hosted_jobs) || return 1
    if [ -e "$BASELINE" ] && [ ! -r "$BASELINE" ]; then
        echo "ENV: baseline $BASELINE exists but is unreadable" >&2; return 2
    fi
    tmp=$(mktemp -d); [ -n "${ST_DIR:-}" ] || trap 'rm -rf -- "${tmp:?}"' EXIT INT TERM
    local base_skip_re='^[[:space:]]*(#|$)'
    printf '%s\n' "$actual" | sed '/^$/d' | sort > "$tmp/a"
    if [ -r "$BASELINE" ]; then
        if ! grep -vE "$base_skip_re" "$BASELINE" > "$tmp/b_raw"; then
            : > "$tmp/b_raw"
        fi
        sort "$tmp/b_raw" > "$tmp/b"
    else
        : > "$tmp/b"
    fi
    new=$(comm -23 "$tmp/a" "$tmp/b")
    stale=$(comm -13 "$tmp/a" "$tmp/b")
    n=$(wc -l < "$tmp/a" | tr -d ' ')
    rm -rf -- "${tmp:?}"; [ -n "${ST_DIR:-}" ] || trap - EXIT INT TERM
    if [ -n "$new" ]; then
        printf 'FAIL  hosted-runner job(s) not in %s (fleet rule: no hosted runners):\n' "$BASELINE"
        printf '%s\n' "$new" | sed 's/^/        /'
    fi
    if [ -n "$stale" ]; then
        printf 'FAIL  stale baseline row(s), those jobs are no longer hosted -- delete them so the list only shrinks:\n'
        printf '%s\n' "$stale" | sed 's/^/        /'
    fi
    [ -z "$new" ] && [ -z "$stale" ] || return 1
    printf 'PASS  %s hosted job(s) remain, all in the shrinking baseline\n' "$n"
}

gate_rc() { RC=0; WF_DIR="$1" BASELINE="$2" check > /dev/null 2>&1 || RC=$?; }

self_test() {
    local bad=0 wf base fix fn=0 fbad=0 want d name
    ST_ROOT="${TMPDIR:-/tmp}"; ST_ROOT="${ST_ROOT%/}"; [ -n "$ST_ROOT" ] || ST_ROOT=/tmp
    IFS= read -r ST_DIR < <(mktemp -d)
    if [[ "$ST_DIR" != "$ST_ROOT"/tmp.* ]]; then
        echo "REFUSED: mktemp gave $ST_DIR" >&2; return 2
    fi
    trap 'case "${ST_DIR:?}" in "$ST_ROOT"/tmp.*) rm -rf -- "${ST_DIR:?}" ;; esac' EXIT
    wf="$ST_DIR/wf"; base="$ST_DIR/base"; mkdir -p "$wf"
    printf 'jobs:\n  a:\n    runs-on: [self-hosted, Linux, clean-room]\n  b:\n    runs-on: ubuntu-latest\n' > "$wf/x.yml"
    printf 'x.yml b\n' > "$base"
    row() { gate_rc "$3" "$4"; if [ "$2" = "$RC" ]; then echo "ok    $1"; else echo "FAIL  $1 (rc $RC, wanted $2)"; bad=$((bad + 1)); fi; }
    row "a hosted job listed in the baseline -> PASS" 0 "$wf" "$base"
    printf '  c:\n    runs-on: ubuntu-24.04\n' >> "$wf/x.yml"
    row "MUST-RED: a NEW hosted job (ubuntu-24.04) not in the baseline -> FAIL" 1 "$wf" "$base"
    printf 'jobs:\n  a:\n    runs-on: [self-hosted, Linux, clean-room]\n' > "$wf/x.yml"
    row "MUST-RED: a baseline row for a job no longer hosted -> FAIL (ratchet)" 1 "$wf" "$base"
    : > "$base"
    row "no hosted jobs and an empty baseline -> PASS (the goal)" 0 "$wf" "$base"
    printf '\t# tab-indented comment\n\t\n' > "$base"
    row "tab-indented comment and blank baseline lines are not rows -> PASS" 0 "$wf" "$base"
    : > "$base"
    printf 'jobs:\n  m:\n    runs-on: macos-14\n' > "$wf/y.yml"
    row "MUST-RED: macos-14 counts as hosted too" 1 "$wf" "$base"
    : > "$wf/y.yml"
    printf 'jobs:\n  mx:\n    strategy:\n      matrix:\n        os: [ubuntu-latest, self-hosted]\n    runs-on: ${{ matrix.os }}\n' > "$wf/x.yml"
    row "MUST-RED: a hosted image behind \${{ matrix.os }} is resolved and caught" 1 "$wf" "$base"
    printf 'jobs:\n  ex:\n    runs-on: ${{ inputs.runner }}\n' > "$wf/x.yml"
    row "MUST-RED: an unresolvable runs-on expression is refused, not passed" 1 "$wf" "$base"
    printf 'jobs:\n  ok:\n    strategy:\n      matrix:\n        r: [[self-hosted, Linux, clean-room]]\n    runs-on: ${{ matrix.r }}\n' > "$wf/x.yml"
    row "a matrix of self-hosted label lists resolves and passes" 0 "$wf" "$base"
    mkdir -p "$ST_DIR/empty"
    row "MUST-RED: zero workflow files is refused (rc 2), never PASS" 2 "$ST_DIR/empty" "$base"
    row "MUST-RED: a missing workflow dir is refused (rc 2)" 2 "$ST_DIR/no-such-dir" "$base"
    mkdir -p "$ST_DIR/lw"
    printf 'jobs:\n  s:\n    runs-on: ubuntu-latest\n' > "$ST_DIR/lw/hosted.txt"
    (cd "$ST_DIR/lw" && ln -sfn hosted.txt x.yml)
    row "MUST-RED: a symlinked workflow file to a hosted job is read, not skipped" 1 "$ST_DIR/lw" "$base"
    printf 'jobs:\n  big:\n    runs-on:\n      group: larger-runners\n      labels: ubuntu-latest\n' > "$wf/x.yml"
    row "MUST-RED: mapping-form runs-on {group, labels: ubuntu-latest} (hosted larger runners)" 1 "$wf" "$base"
    printf 'jobs:\n  odd:\n    runs-on:\n      image: whatever\n' > "$wf/x.yml"
    row "MUST-RED: a mapping runs-on with an unknown key is refused as unverifiable" 1 "$wf" "$base"
    fix="$here/../tests/fixtures/hosted-runners"
    if [ ! -d "$fix" ]; then echo "FAIL  missing fixtures dir: $fix"; bad=$((bad + 1)); else
        for d in "$fix"/*/; do
            [ -d "$d" ] || continue
            name="${d%/}"; name="${name##*/}"; fn=$((fn + 1))
            IFS= read -r -t 5 want < "$d/expect" || want=""
            gate_rc "$d/wf" "$d/baseline"
            if [ "$RC" != "$want" ]; then echo "FAIL  fixture $name (rc $RC, wanted $want)"; fbad=$((fbad + 1)); fi
        done
        [ "$fn" -gt 0 ] || { echo "FAIL  zero fixtures under $fix"; fbad=$((fbad + 1)); }
        echo "check_no_hosted_runners fixtures: $fn cases, $fbad failed"
        bad=$((bad + fbad))
    fi
    local res=FAIL
    [ "$bad" = 0 ] && res=PASS
    echo "check_no_hosted_runners self-test: $res ($bad failed)"
    [ "$bad" = 0 ]
}

case "${1:-}" in
    "") check ;;
    --self-test) self_test ;;
    *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
esac
