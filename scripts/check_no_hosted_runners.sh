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
#   release.yml    paiml/infra clean-room-gate.yml@ba2f56a7   not readable from this repo's token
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

hosted_jobs() { # prints "<file> <job>" for every job whose runs-on names a hosted image
    local f fail=0 tmp readable ndoc yq_bad bool_bad
    local yq_chk='([.. | tag | select(. != "!!map" and . != "!!str" and . != "!!seq" and . != "!!bool" and . != "!!int" and . != "!!float" and . != "!!null")] | length) + ([.. | select(tag == "!!map") | keys | .[] | select(tag != "!!str")] | length) + ([.. | select(tag == "!!map") | select((keys | length) != (keys | unique | length))] | length)'
    local bool_q="[.. | select(tag == \"!!bool\") | select(. != \"true\" and . != \"false\" and . != \"True\" and . != \"False\" and . != \"TRUE\" and . != \"FALSE\")] | length"
    local raw_re='%TAG|!(!|<)|\xC2\x85|\xE2\x80[\xA8\xA9]|\r(?!$)|^[ \t]*---(?:[ \t]+[^ \t\r]|[^ \t\r-])|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]'
    local mark_re='^[ \t]*---'
    local anchor_re='[&][A-Za-z0-9_.-]+'
    tmp=$(mktemp -d)
    while IFS= read -r f; do
        if LC_ALL=C grep -q -P "$raw_re" "$f"; then refuse_file "$f" "disallowed tag, %TAG, line-separator, doc-marker content, or control char"; fail=1; continue; fi
        LC_ALL=C grep -c -P "$mark_re" "$f" > "$tmp/ndoc" 2> /dev/null || true
        IFS= read -r ndoc < "$tmp/ndoc" || ndoc=0
        if [ "${ndoc:-0}" -gt 1 ]; then refuse_file "$f" "more than one YAML document"; fail=1; continue; fi
        LC_ALL=C grep -oE "$anchor_re" "$f" > "$tmp/anchors" || true
        sort -o "$tmp/anchors" "$tmp/anchors"
        uniq -d "$tmp/anchors" > "$tmp/dups" || true
        if [ -s "$tmp/dups" ]; then refuse_file "$f" "a YAML anchor is defined twice"; fail=1; continue; fi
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
    rm -rf -- "${tmp:?}"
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
    tmp=$(mktemp -d)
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
    rm -rf -- "${tmp:?}"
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
    if [ -d "$fix" ]; then
        for d in "$fix"/*/; do
            name="${d%/}"; name="${name##*/}"; fn=$((fn + 1))
            IFS= read -r -t 5 want < "$d/expect" || want=""
            gate_rc "$d/wf" "$d/baseline"
            if [ "$RC" != "$want" ]; then echo "FAIL  fixture $name (rc $RC, wanted $want)"; fbad=$((fbad + 1)); fi
        done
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
