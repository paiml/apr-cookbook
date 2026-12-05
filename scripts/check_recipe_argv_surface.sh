#!/usr/bin/env bash
# Interim argv check for recipes/apr/**.yaml against ONE apr binary's --help (#3769 draft).
#
# NOT the cookbook-recipe-v1 SHACL shape (aprender#3769 done_when 1, not built yet). It
# checks one thing: every `--flag` a recipe's argv uses is listed by `apr <verb> --help`
# on the given binary. A removed or misspelt flag is a failure. Nothing is run.
# Usage: check_recipe_argv_surface.sh <apr-binary> [recipes-dir]; exit 1 on any miss.
#
# Bash port of the former checker (apr-cookbook#473). Pure bash and coreutils:
# recipes are read with a small YAML scanner that covers the forms the corpus uses
# (a top-level `id:` scalar, a flow or block `argv:` sequence of plain, "double" or
# 'single' quoted scalars).
set -euo pipefail
export LC_ALL=C

if [ "$#" -lt 1 ]; then
  echo "usage: check_recipe_argv_surface.sh <apr-binary> [recipes-dir]" >&2
  exit 1
fi
apr=$1
if [ "$#" -ge 2 ]; then
  root=$2
else
  root=recipes/apr
fi
if [ -z "$root" ]; then
  root=.
fi
if ! command -v "$apr" >/dev/null 2>&1; then
  echo "check_recipe_argv_surface.sh: cannot run apr binary: $apr" >&2
  exit 1
fi

# ---- YAML scanner state -------------------------------------------------------
S=""      # text being scanned
POS=0     # cursor into S
SCALAR="" # last scalar parsed
ITEMS=()  # argv items parsed from one recipe
WHY=""    # reason a scan failed closed
NONSTR=0  # 1 when an argv item is an unquoted YAML non-string (int, bool, null, ...)

# True when an unquoted YAML scalar would load as a non-string (PyYAML rules, the subset
# that matters here). The former checker crashed on such an argv item.
is_nonstr_scalar() {
  local v=$1
  case $v in
    '=' | '<<' | '' | '~' | null | Null | NULL | true | True | TRUE | false | False | FALSE) return 0 ;;
    yes | Yes | YES | no | No | NO | on | On | ON | off | Off | OFF) return 0 ;;
  esac
  [[ $v =~ ^[-+]?[0-9][0-9_]*$ ]] && return 0
  [[ $v =~ ^0x[0-9a-fA-F_]+$ || $v =~ ^0o[0-7_]+$ || $v =~ ^0b[01_]+$ ]] && return 0
  [[ $v =~ ^[-+]?[0-9_]*\.[0-9_]*([eE][-+]?[0-9]+)?$ ]] && [[ $v =~ [0-9_] ]] && return 0
  [[ $v =~ ^[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+$ ]] && return 0
  [[ $v =~ ^[-+]?\.(inf|Inf|INF)$ || $v == .nan || $v == .NaN || $v == .NAN ]] && return 0
  [[ $v =~ ^[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}($|[Tt\ \t]) ]] && return 0
  [[ $v =~ ^[-+]?[0-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?$ ]] && return 0
  [[ $v =~ ^[-+]?0[xXoObB] ]] && return 0
  return 1
}

# Skip spaces, tabs, line breaks and `#` comments (only ever called between tokens).
skip_ws() {
  local c
  while :; do
    c=${S:POS:1}
    case $c in
      ' ' | $'\t' | $'\n' | $'\r') POS=$((POS + 1)) ;;
      '#')
        while [ -n "${S:POS:1}" ] && [ "${S:POS:1}" != $'\n' ]; do
          POS=$((POS + 1))
        done
        ;;
      *) return 0 ;;
    esac
  done
}

# True for a character that may follow a block `-` indicator: space, tab or line end.
is_blank_or_eol() {
  case $1 in
    '' | ' ' | $'\t' | $'\n' | $'\r') return 0 ;;
  esac
  return 1
}

# Decode a `\x`, `\u` or `\U` escape of $1 hex digits at POS into `out` (the caller's
# local). ASCII is decoded; anything else (and NUL) becomes U+FFFD, which no flag matches.
decode_hex() {
  local n=$1 h cp
  h=${S:POS:n}
  if [ "${#h}" -ne "$n" ] || [[ ! $h =~ ^[0-9a-fA-F]+$ ]]; then
    return 1
  fi
  POS=$((POS + n))
  cp=$((16#$h))
  if [ "$cp" -gt 1114111 ] || { [ "$cp" -ge 55296 ] && [ "$cp" -le 57343 ]; }; then
    unsupported "escape beyond U+10FFFF or a UTF-16 surrogate"
    return 1
  fi
  if [ "$cp" -ge 1 ] && [ "$cp" -lt 128 ]; then
    printf -v h '%b' "$(printf '\\x%02x' "$cp")"
    out+=$h
  else
    out+=$'\357\277\275'
  fi
}

# Parse one scalar at POS into SCALAR. $1 is `flow` or `block`.
parse_scalar() {
  local c out="" esc prev=" "
  c=${S:POS:1}
  if [ "$c" = '"' ]; then
    POS=$((POS + 1))
    while :; do
      c=${S:POS:1}
      if [ -z "$c" ]; then
        return 1
      fi
      POS=$((POS + 1))
      if [ "$c" = '"' ]; then
        break
      fi
      if [ "$c" = $'\n' ]; then
        # A line break inside a quoted scalar folds in YAML; not supported: fail closed.
        return 1
      fi
      if [ "$c" = '\' ]; then
        esc=${S:POS:1}
        POS=$((POS + 1))
        case $esc in
          n) out+=$'\n' ;;
          t | $'\t') out+=$'\t' ;;
          r) out+=$'\r' ;;
          a) out+=$'\a' ;;
          b) out+=$'\b' ;;
          e) out+=$'\e' ;;
          f) out+=$'\f' ;;
          v) out+=$'\v' ;;
          ' ' | '"' | '/' | '\') out+=$esc ;;
          0 | N | _ | L | P) out+=$'\357\277\275' ;;
          x) decode_hex 2 || return 1 ;;
          u) decode_hex 4 || return 1 ;;
          U) decode_hex 8 || return 1 ;;
          *) return 1 ;;
        esac
      else
        out+=$c
      fi
    done
  elif [ "$c" = "'" ]; then
    POS=$((POS + 1))
    while :; do
      c=${S:POS:1}
      if [ -z "$c" ] || [ "$c" = $'\n' ]; then
        return 1
      fi
      POS=$((POS + 1))
      if [ "$c" = "'" ]; then
        if [ "${S:POS:1}" = "'" ]; then
          out+="'"
          POS=$((POS + 1))
        else
          break
        fi
      else
        out+=$c
      fi
    done
  else
    while :; do
      c=${S:POS:1}
      if [ -z "$c" ] || [ "$c" = $'\n' ] || [ "$c" = $'\r' ]; then
        break
      fi
      if [ "$1" = flow ]; then
        case $c in
          ',' | ']' | '[' | '{' | '}') break ;;
        esac
      fi
      if [ "$c" = '#' ] && { [ "$prev" = ' ' ] || [ "$prev" = $'\t' ]; }; then
        break
      fi
      out+=$c
      prev=$c
      POS=$((POS + 1))
    done
    out="${out%"${out##*[![:space:]]}"}"
    if [[ $out == *$'\t'* ]]; then
      NONSTR=1
    fi
    if is_nonstr_scalar "$out"; then
      NONSTR=1
    fi
  fi
  SCALAR=$out
}

# Fail closed: record the unsupported construct in WHY and return 1.
unsupported() {
  WHY="unsupported YAML construct: $1"
  return 1
}

# True when the previous character is a space or tab (so a `#` there starts a comment).
prev_is_blank() {
  [ "${S:POS-1:1}" = ' ' ] || [ "${S:POS-1:1}" = $'\t' ]
}

# Fail closed on an unquoted argv item that is not a plain string scalar: a tag, anchor,
# alias, directive, nested collection or mapping. $1 is the item's first character and
# $2 its parsed text.
check_plain_item() {
  case $1 in
    '!') unsupported "tag (!) on an argv item"; return 1 ;;
    '&') unsupported "anchor (&) on an argv item"; return 1 ;;
    '*') unsupported "alias (*) as an argv item"; return 1 ;;
    '[' | '{') unsupported "nested collection as an argv item"; return 1 ;;
    ',' | ']' | '}') unsupported "flow indicator $1 starting a scalar"; return 1 ;;
    '|' | '>') unsupported "block scalar indicator $1 starting a scalar"; return 1 ;;
    '?' | '%' | '@' | '`') unsupported "indicator $1 starting an argv item"; return 1 ;;
    ':') unsupported "mapping indicator (:) starting an argv item"; return 1 ;;
    '-') if is_blank_or_eol "${2:1:1}"; then unsupported "nested sequence as an argv item"; return 1; fi ;;
  esac
  if [[ $2 == *": "* || $2 == *":" || $2 == *":"$'\t'* ]]; then
    unsupported "mapping (key: value) as an argv item"
    return 1
  fi
}

# After the sequence: only blanks, comments and line breaks may follow before the end of
# the text or a new column-0 key; anything else is a continuation this scanner skips.
check_seq_end() {
  skip_ws
  if [ -n "${S:POS:1}" ] && [ "${S:POS-1:1}" != $'\n' ]; then
    unsupported "text after or inside the argv sequence"
  fi
}

# Column (0-based) of POS within its line; fails when POS is on the `argv:` line itself.
col_of() {
  local i=$POS
  COL=0
  while [ "$i" -gt 0 ]; do
    i=$((i - 1))
    if [ "${S:i:1}" = $'\n' ]; then
      return 0
    fi
    COL=$((COL + 1))
  done
  return 1
}

# Parse the argv sequence at POS into ITEMS. Flow `[a, b]` or block `- a` lines.
parse_argv() {
  local c start first expect=item dash_col=-1
  ITEMS=()
  skip_ws
  c=${S:POS:1}
  if [ "$c" = '[' ]; then
    if col_of && [ "$COL" -eq 0 ]; then
      unsupported "flow argv sequence at column 0"
      return 1
    fi
    POS=$((POS + 1))
    while :; do
      skip_ws
      c=${S:POS:1}
      case $c in
        '') unsupported "unterminated flow sequence" || return 1 ;;
        ']')
          POS=$((POS + 1))
          check_seq_end
          return
          ;;
        ',')
          [ "$expect" = sep ] || unsupported "empty entry in flow sequence" || return 1
          expect=item
          POS=$((POS + 1))
          ;;
        '[' | '{' | '}') unsupported "nested collection or stray $c in flow sequence" || return 1 ;;
        *)
          [ "$expect" = item ] || unsupported "flow scalar continued over lines or without a comma" || return 1
          first=$c
          start=$POS
          parse_scalar flow || return 1
          # A scalar that consumed nothing would loop forever: fail closed.
          [ "$POS" -gt "$start" ] || unsupported "unreadable flow item" || return 1
          case $first in '"' | "'") ;; *) check_plain_item "$first" "$SCALAR" || return 1; if [[ $SCALAR == *\?* ]]; then unsupported "? inside a plain flow scalar"; return 1; fi ;; esac
          ITEMS+=("$SCALAR")
          expect=sep
          ;;
      esac
          done
  elif [ "$c" = '-' ] && is_blank_or_eol "${S:POS+1:1}"; then
    while :; do
      skip_ws
      c=${S:POS:1}
      if [ "$c" != '-' ] || ! is_blank_or_eol "${S:POS+1:1}"; then
        break
      fi
      col_of || unsupported "block sequence on the argv: line" || return 1
      if [ "$dash_col" -lt 0 ]; then
        dash_col=$COL
      elif [ "$COL" -ne "$dash_col" ]; then
        unsupported "block item indented differently from the first (wrapped scalar or nesting)" || return 1
      fi
      POS=$((POS + 1))
      while [ "${S:POS:1}" = ' ' ] || [ "${S:POS:1}" = $'\t' ]; do
        POS=$((POS + 1))
      done
      c=${S:POS:1}
      # A null item (`-` then a line break), a block scalar (`|`, `>`) or a comment-only
      # item is a form this scanner does not read: fail closed rather than skip it.
      case $c in
        '' | $'\n' | $'\r' | '#' | '|' | '>') unsupported "null item, comment-only item or block scalar in argv" || return 1 ;;
      esac
      first=$c
      parse_scalar block || return 1
      case $first in '"' | "'") ;; *) check_plain_item "$first" "$SCALAR" || return 1 ;; esac
      ITEMS+=("$SCALAR")
      # Nothing but a comment may follow the item on its line (no wrapped scalars).
      while [ "${S:POS:1}" = ' ' ] || [ "${S:POS:1}" = $'\t' ]; do
        POS=$((POS + 1))
      done
      c=${S:POS:1}
      case $c in
        '' | $'\n' | $'\r') ;;
        '#') prev_is_blank || unsupported "# not preceded by a blank" || return 1 ;;
        *) unsupported "text after a quoted argv item" || return 1 ;;
      esac
    done
    check_seq_end || return 1
    [ "${#ITEMS[@]}" -gt 0 ]
  else
    unsupported "argv is neither a flow nor a block sequence"
  fi
}

# Print the line number of the one column-0 `$2:` key of FILE. Fails closed on none, on a
# second one (it could sit inside a multi-line quoted scalar) and on a multi-document file.
single_key_line() {
  local f=$1 key=$2 lines count
  if grep -Eq '^(---|\.\.\.)' -- "$f"; then
    WHY="unsupported YAML construct: document marker (multi-document file)"
    return 1
  fi
  # Count every column-0 spelling of the key (plain, quoted, space before the colon): a
  # second spelling is a duplicate key that overwrites the first in a real loader.
  lines=$({ grep -En "^[\"']?${key}[\"']?[[:space:]]*:" -- "$f" || true; } | cut -d: -f1)
  count=$(printf '%s' "$lines" | grep -c . || true)
  if [ "$count" -ne 1 ]; then
    WHY="expected exactly one top-level $key: key, found $count"
    return 1
  fi
  if ! sed -n "${lines}p" -- "$f" | grep -Eq "^$key:([[:space:]]|\$)"; then
    WHY="unsupported YAML construct: top-level $key key is quoted, spaced before the colon or glued to its value"
    return 1
  fi
  printf '%s\n' "$lines"
}

# Read the top-level `id:` scalar of FILE into RID.
read_id() {
  local f=$1 ln first rest
  ln=$(single_key_line "$f" id) || return 1
  S=$(tail -n +"$ln" -- "$f")
  S=${S#id:}
  POS=0
  first=${S%%$'\n'*}
  if [[ $first =~ ^[[:space:]]*(#.*)?$ ]]; then
    WHY="id has no value on its own line"
    return 1
  fi
  NONSTR=0
  skip_ws
  first=${S:POS:1}
  parse_scalar block || return 1
  RID=$SCALAR
  case $first in '"' | "'") ;; *) check_plain_item "$first" "$SCALAR" || return 1 ;; esac
  case $first in '|' | '>') WHY="id is a block scalar"; return 1 ;; esac
  if [ "$NONSTR" -ne 0 ]; then
    WHY="id is not a string scalar"
    return 1
  fi
  rest=${S:POS}
  rest=${rest%%$'\n'*}
  if [[ ! $rest =~ ^[[:space:]]*(#.*)?$ ]]; then
    WHY="text after the id value"
    return 1
  fi
  rest=${S:POS}
  if [[ $rest == *$'\n'* ]]; then rest=${rest#*$'\n'}; else rest=""; fi
  while [[ $rest =~ ^[[:space:]]*(#[^$'\n']*)?$'\n' ]]; do rest=${rest#*$'\n'}; done
  if [[ $rest =~ ^[[:space:]] ]]; then
    WHY="id value continues on the next line"
    return 1
  fi
  [ -n "$RID" ]
}

# Read the top-level `argv:` sequence of FILE into ITEMS.
read_argv() {
  local f=$1 ln
  ln=$(single_key_line "$f" argv) || return 1
  S=$(tail -n +"$ln" -- "$f")
  S=${S#argv:}
  POS=0
  parse_argv
}

# Quote a flag as the former checker repr() did, for the missing-flag list.
quote_repr() {
  local s=$1 q="'"
  if [[ $s == *"'"* && $s != *'"'* ]]; then
    q='"'
  fi
  s=${s//\\/\\\\}
  s=${s//$'\n'/\\n}
  s=${s//$'\t'/\\t}
  s=${s//$'\r'/\\r}
  if [ "$q" = "'" ]; then
    s=${s//\'/\\\'}
  fi
  printf '%s%s%s' "$q" "$s" "$q"
}

# ---- document-wide fail-closed pre-scan (Refs apr-cookbook#495) ----------------------
# The recipe reader only parses `id:` and `argv:`. Everything else in the document used
# to be skipped, so a construct that makes a real YAML loader crash or mis-type a value
# anywhere in the file went unseen. This pre-scan is deliberately conservative: it does
# not reproduce a loader, it refuses on doubt. Quote a value to make it a plain string.

# True for an unquoted scalar that matches a YAML 1.1 implicit-resolver shape which is
# NOT a plain int, plain float, true/false or null: the shapes a loader mis-types or
# rejects (merge, `=`, yes/no/on/off, prefixed or underscored numbers, leading zeros,
# huge ints, exponent floats, .inf/.nan, sexagesimals, timestamps).
is_risky_scalar() {
  local v=$1
  case $v in
    yes | Yes | YES | no | No | NO | on | On | ON | off | Off | OFF | '=' | '<<') return 0 ;;
  esac
  [[ $v =~ ^[-+]?0[xXoObB] ]] && return 0
  [[ $v =~ ^[-+]?0[0-9] ]] && return 0
  [[ $v =~ ^[-+]?[0-9]{19,}$ ]] && return 0
  [[ $v =~ ^[-+]?[0-9.]+$ && $v =~ [0-9]{19,} ]] && return 0
  [[ $v =~ ^[-+]?[0-9.][0-9a-fA-F_.:eE+-]*$ && $v == *_* ]] && return 0
  [[ $v =~ ^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+$ ]] && return 0
  [[ $v =~ ^[-+]?\.(inf|Inf|INF|nan|NaN|NAN)$ ]] && return 0
  [[ $v =~ ^[-+]?[0-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?$ ]] && return 0
  [[ $v =~ ^[0-9]{4}-[0-9]{1,2}-[0-9]{1,2} ]] && return 0
  return 1
}

QS=$'\001' # blanked quoted scalar; control chars are refused, so it never occurs in input

# Blank one document line for the pre-scan: each quoted scalar becomes QS and a comment
# is dropped. One left-to-right pass. A quote opens only at a token start: line start,
# after `[`, `{` or `,`, after `: ` or a closed quoted key (`"k":`), or after block `-`
# indicators. Any other quote is plain text (YAML reads it the same way). A quote still
# open at line end (a multi-line quoted scalar), an invalid double-quote escape and text
# glued to a closing quote are refused. Result in STRIPPED.
strip_line() {
  local s=$1 i=0 n c sig="" ws=1 q out="" opens hexn=0 nx cp depth=$DEPTH stk=$FSTK j nxt
  n=${#s}
  while [ "$i" -lt "$n" ]; do
    c=${s:i:1}
    case $c in
      ' ' | $'\t') ws=1; out+=$c; i=$((i + 1)); continue ;;
      '#')
        if [ "$ws" -eq 1 ]; then break; fi
        case $sig in
          '[' | '{' | ',' | ']' | '}')
            WHY="unsupported YAML construct: comment glued to a flow delimiter"
            return 1
            ;;
        esac
        ;;
      '"' | "'" | '[' | '{')
        opens=0
        case $sig in
          '' | '[' | '{') opens=1 ;;
          ',') if [ "$depth" -gt 0 ]; then opens=1; fi ;;
          ':') if [ "$ws" -eq 1 ] || [[ $out =~ ${QS}[[:space:]]*:$ ]]; then opens=1; fi ;;
          '-') if [[ $out =~ ^([[:space:]]*-[[:space:]]+)+$ ]]; then opens=1; fi ;;
        esac
        if [ "$c" = '[' ] || [ "$c" = '{' ]; then
          if [ "$depth" -eq 0 ] && [ "$sig" = ":" ] && [ "$ws" -eq 0 ] && [[ $out =~ ${QS}[[:space:]]*:$ ]]; then
            WHY="unsupported YAML construct: flow opener glued to a quoted key colon"
            return 1
          fi
          if [ "$opens" -eq 1 ]; then
            if [ "${stk: -1}" = "{" ] && { [ "$sig" = "{" ] || [ "$sig" = "," ]; }; then
              WHY="unsupported YAML construct: flow collection as a mapping key"
              return 1
            fi
            depth=$((depth + 1))
            stk+=$c
            sig=$c
          else
            sig=x
          fi
          out+=$c
          ws=0
          i=$((i + 1))
          continue
        fi
        if [ "$opens" -eq 1 ]; then
          q=$c
          i=$((i + 1))
          while :; do
            if [ "$i" -ge "$n" ]; then
              WHY="unsupported YAML construct: quoted scalar not closed on its line"
              return 1
            fi
            c=${s:i:1}
            if [ "$q" = '"' ] && [ "$c" = '\' ]; then
              hexn=0
              case ${s:i+1:1} in
                0 | a | b | t | n | v | f | r | e | ' ' | $'\t' | '"' | '/' | '\' | N | _ | L | P) i=$((i + 2)) ;;
                x) hexn=2; i=$((i + 2)) ;;
                u) hexn=4; i=$((i + 2)) ;;
                U) hexn=8; i=$((i + 2)) ;;
                *) WHY="unsupported YAML construct: invalid escape in a double-quoted scalar"; return 1 ;;
              esac
              if [ "$hexn" -gt 0 ]; then
                if [ "${#s}" -lt $((i + hexn)) ] || [[ ! ${s:i:hexn} =~ ^[0-9a-fA-F]+$ ]]; then
                  WHY="unsupported YAML construct: invalid hex escape in a double-quoted scalar"
                  return 1
                fi
                cp=$((16#${s:i:hexn}))
                if [ "$cp" -gt 1114111 ] || { [ "$cp" -ge 55296 ] && [ "$cp" -le 57343 ]; }; then
                  WHY="unsupported YAML construct: escape beyond U+10FFFF or a UTF-16 surrogate"
                  return 1
                fi
                i=$((i + hexn))
              fi
              continue
            fi
            if [ "$c" = "$q" ]; then
              if [ "$q" = "'" ] && [ "${s:i+1:1}" = "'" ]; then
                i=$((i + 2))
                continue
              fi
              break
            fi
            i=$((i + 1))
          done
          i=$((i + 1))
          nx=${s:i:1}
          case $nx in
            '' | ' ' | $'\t' | ',' | ']' | '}' | ':') ;;
            *) WHY="unsupported YAML construct: text glued to a closing quote"; return 1 ;;
          esac
          # Round 13: what follows a closing quote (past blanks) must be a comment, a
          # flow delimiter or a key colon; plain text after a quoted scalar is an error.
          j=$i
          while [ "${s:j:1}" = ' ' ] || [ "${s:j:1}" = $'\t' ]; do j=$((j + 1)); done
          nxt=${s:j:1}
          if [ "$j" -gt "$i" ]; then
            case $nxt in
              '' | '#' | ',' | ']' | '}' | ':') ;;
              *) WHY="unsupported YAML construct: text after a closing quote"; return 1 ;;
            esac
          fi
          if [ "$depth" -eq 0 ]; then
            case $nxt in
              ',' | ']' | '}') WHY="unsupported YAML construct: flow delimiter after a block-level quoted scalar"; return 1 ;;
              ':')
                case ${s:j+1:1} in
                  '' | ' ' | $'\t') ;;
                  *) WHY="unsupported YAML construct: quoted key colon not followed by a space"; return 1 ;;
                esac
                ;;
            esac
          fi
          out+=$QS
          sig=$QS
          ws=0
          continue
        fi
        ;;
    esac
    if [ "$depth" -gt 0 ] && { [ "$c" = '|' ] || [ "$c" = '>' ]; }; then
      case $sig in
        '[' | '{' | ',' | ':')
          WHY="unsupported YAML construct: block scalar indicator inside a flow collection"
          return 1
          ;;
      esac
    fi
    case $c in
      ']' | '}')
        if [ "$depth" -gt 0 ]; then
          if { [ "$c" = ']' ] && [ "${stk: -1}" != "[" ]; } || { [ "$c" = '}' ] && [ "${stk: -1}" != "{" ]; }; then
            WHY="unsupported YAML construct: mismatched flow closer"
            return 1
          fi
          depth=$((depth - 1))
          stk=${stk%?}
          case ${s:i+1:1} in
            '' | ' ' | $'\t' | ',' | ']' | '}') ;;
            *) WHY="unsupported YAML construct: text glued to a flow closer"; return 1 ;;
          esac
        elif [ "$sig" = ']' ] || [ "$sig" = '}' ]; then
          WHY="unsupported YAML construct: extra flow closer"
          return 1
        fi
        ;;
    esac
    out+=$c
    sig=$c
    ws=0
    i=$((i + 1))
  done
  STRIPPED=$out
  DEPTH=$depth
  FSTK=$stk
}

# Refuse (return 1, WHY set) a whole document that holds a construct this checker does
# not model: NUL byte, control char, invalid UTF-8, line-break lookalike, tab, merge key,
# tag, anchor, alias, complex key, reserved indicator, or a risky plain scalar anywhere.
check_document() {
  local f=$1 line tok rest sep
  local flow_sep='[][{},]'
  if [ "$(tr -d '\000' <"$f" | wc -c)" -ne "$(wc -c <"$f")" ]; then
    WHY="unsupported YAML construct: NUL byte"
    return 1
  fi
  if tr -d '\t' <"$f" | LC_ALL=C grep -q '[[:cntrl:]]'; then
    WHY="unsupported YAML construct: control character (CR, VT, FF, ESC, ...)"
    return 1
  fi
  if ! iconv -f UTF-8 -t UTF-8 <"$f" >/dev/null 2>&1; then
    WHY="unsupported YAML construct: invalid UTF-8"
    return 1
  fi
  if LC_ALL=C grep -qF -e $'\xc2\x85' -e $'\xe2\x80\xa8' -e $'\xe2\x80\xa9' -e $'\xef\xbf\xbe' -e $'\xef\xbf\xbf' -e $'\xef\xbb\xbf' -- "$f" ||
    LC_ALL=C grep -q $'\xc2[\x80-\x9f]' -- "$f"; then
    WHY="unsupported YAML construct: C1 control, Unicode line break or noncharacter"
    return 1
  fi
  DEPTH=0
  FSTK=""
  local pend cpfx cline has_key is_dash cont_thr=-1 prev_end="" had_depth raw pre blk=-1 prev_dash_ind=-1 bci=-1 blank_max=0 prev_ind=-1 pfx tpfx
  local hdig re_hdr='^[[:space:]]*(-[[:space:]]+)*(([^][:space:]{},#!&*|>"'"'"'-][^:]*):[[:space:]]+)?[|>]([1-9][+-]?|[+-][1-9]?)?[[:space:]]*$'
  while IFS= read -r line || [ -n "$line" ]; do
    raw=$line
    if [ "$blk" -ge 0 ]; then
      pre=${raw%%[! ]*}
      if [[ -z ${raw//[[:space:]]/} ]]; then
        if [ "$bci" -lt 0 ] && [ "${#raw}" -gt "$blank_max" ]; then blank_max=${#raw}; fi
        continue
      fi
      if [ "${#pre}" -gt "$blk" ]; then
        if [ "$bci" -lt 0 ]; then
          bci=${#pre}
          if [ "$blank_max" -gt "$bci" ]; then
            WHY="unsupported YAML construct: block scalar leading blank line indented past its first content line"
            return 1
          fi
        elif [ "${#pre}" -lt "$bci" ]; then
          WHY="unsupported YAML construct: block scalar line dedents below its first content line"
          return 1
        fi
        continue
      fi
      blk=-1
      bci=-1
    fi
    had_depth=$DEPTH
    if [ "$had_depth" -gt 0 ] && [[ $raw =~ ^[^[:space:]#] ]]; then
      WHY="unsupported YAML construct: column-0 line inside a flow collection"
      return 1
    fi
    if [ "${FSTK: -1}" = "{" ] && [[ $raw =~ ^[[:space:]]*[\[\{] && $prev_end =~ [\{,]$ ]]; then
      WHY="unsupported YAML construct: flow collection as a mapping key"
      return 1
    fi
    strip_line "$line" || return 1
    line=$STRIPPED
    if [ "$had_depth" -gt 0 ] && [[ -n $line && ! $line =~ ^[[:space:]]*[\]\}] ]] &&
      [[ -n $prev_end && ! $prev_end =~ [\[\{,:]$ ]]; then
      WHY="unsupported YAML construct: multiline plain scalar inside a flow collection"
      return 1
    fi
    pre=${raw%%[! ]*}
    if [ "$had_depth" -eq 0 ] && [[ $line =~ ^[[:space:]]*(-[[:space:]]+)*[\[\{] ]] && [[ -z $prev_end || ! ( $prev_end =~ :$ || ( $line =~ ^[[:space:]]*-[[:space:]] && $prev_dash_ind == "${#pre}" ) ) ]]; then
      WHY="unsupported YAML construct: flow collection continuing a plain scalar"
      return 1
    fi
    if [ "$had_depth" -eq 0 ] && [[ $prev_end =~ :$ ]] && [[ $line =~ ^[[:space:]]*(-[[:space:]]+)*[\[\{] ]]; then
      if [[ $line =~ ^[[:space:]]*-[[:space:]] ]]; then
        if [ "${#pre}" -lt "$prev_ind" ]; then
          WHY="unsupported YAML construct: flow item dedented below its key"
          return 1
        fi
      elif [ "${#pre}" -le "$prev_ind" ]; then
        WHY="unsupported YAML construct: flow value not indented under its key"
        return 1
      fi
    fi
    pend=$prev_end
    if [[ -n ${line//[[:space:]]/} ]]; then
      # A "- " line only counts as a block-sequence item when anchored: no open
      # flow, and it follows a "key:" line or a sibling item at the same indent.
      # Otherwise it is a plain-scalar continuation and must not arm the
      # flow-continuation exemption (round 11).
      local new_dash=-1
      if [ "$had_depth" -eq 0 ] && [[ $line =~ ^[[:space:]]*-[[:space:]] ]] &&
        { [[ $prev_end =~ :$ ]] || [[ $prev_dash_ind == "${#pre}" ]]; }; then
        new_dash=${#pre}
      fi
      prev_end=$line
      prev_dash_ind=$new_dash
      prev_ind=${#pre}
      while [[ $prev_end == *[[:space:]] ]]; do prev_end=${prev_end%?}; done
    fi
    if [[ $line == *$'\t'* ]]; then
      WHY="unsupported YAML construct: tab outside a quoted scalar"
      return 1
    fi
    if [[ $line =~ (^|[[:space:][{,]|${QS}[[:space:]]*:)\<\<([[:space:]]*:|$) ]]; then
      WHY="unsupported YAML construct: merge key (<<)"
      return 1
    fi
    if [[ $line =~ (^|[[:space:][{,]|${QS}[[:space:]]*:)[\!\&\*] ]]; then
      WHY="unsupported YAML construct: tag (!), anchor (&) or alias (*)"
      return 1
    fi
    if [[ $line =~ (^[[:space:]]*(-[[:space:]]+)*|:[[:space:]]+|[\[\{,][[:space:]]*|${QS}[[:space:]]*:[[:space:]]*)[@\`%] ]]; then
      WHY="unsupported YAML construct: reserved indicator (@ \` %) at a value start"
      return 1
    fi
    if [[ $line =~ [\]\}][[:space:]]*: || $line =~ ^[[:space:]]*: || $line =~ [\{,][[:space:]]*:([[:space:]]|$) || $line =~ (^|[[:space:][{,])\?([[:space:]]|$) || $line =~ ${QS}[[:space:]]*:[[:space:]]*[?:] || $line =~ [\[\{,][[:space:]]*\? ]]; then
      WHY="unsupported YAML construct: flow collection, empty or explicit (?) mapping key"
      return 1
    fi
    if [[ ! $line =~ (^[[:space:]]*|:[[:space:]]+|-[[:space:]]+)[\[\{] ]]; then
      sep=${line//: /$'\002'}
      sep=${sep/%:/$'\002'}
      sep=${sep//[!$'\002']/}
      if [ "${#sep}" -ge 2 ]; then
        WHY="unsupported YAML construct: unquoted ': ' inside a plain value"
        return 1
      fi
    fi
    if [[ $line =~ (^[[:space:]]*|:[[:space:]]+|-[[:space:]]+)[\|\>] ]]; then
      if [[ ! $line =~ $re_hdr ]]; then
        WHY="unsupported YAML construct: invalid block scalar header"
        return 1
      fi
      if [[ $line =~ ^[[:space:]]*[\|\>] ]]; then
        WHY="unsupported YAML construct: block scalar header on its own line"
        return 1
      fi
      if [ "$DEPTH" -eq 0 ]; then
        # blk = indent of the parent node: the key column of `key: |` / `- key: |`,
        # or the dash column of a bare `- |` (round 12).
        [[ $raw =~ ^([ ]*(-[ ]+)*) ]]
        pfx=${BASH_REMATCH[1]}
        if [[ $line =~ ^[[:space:]]*(-[[:space:]]+)*[\|\>] ]]; then
          tpfx=${pfx%"${pfx##*[! ]}"}
          blk=$((${#tpfx} - 1))
        else
          blk=${#pfx}
        fi
        bci=-1
        blank_max=0
        hdig=${line##*[|>]}
        hdig=${hdig//[!1-9]/}
        if [ -n "$hdig" ]; then bci=$((blk + hdig)); fi
      fi
    fi
    # Round 13: block-level structure. A line more indented than a scalar-valued entry
    # is a plain-scalar continuation and may hold no key, quoted key or block header; a
    # line that is not a continuation must be a key entry, a "- " item or the value
    # under a "key:" line, never a bare scalar (this also catches content that fell out
    # of a block scalar by indenting no deeper than its parent).
    if [ "$had_depth" -eq 0 ] && [[ -n ${line//[[:space:]]/} ]]; then
      cpfx=""
      [[ $line =~ ^[\ ]*(-[\ ]+)* ]] && cpfx=${BASH_REMATCH[0]}
      cline=${line%"${line##*[![:space:]]}"}
      local cplen=${#cpfx}
      has_key=0
      [[ ${line:cplen} =~ (:[[:space:]]|:$|${QS}[[:space:]]*:) ]] && has_key=1
      is_dash=0
      [[ $line =~ ^[[:space:]]*-([[:space:]]|$) ]] && is_dash=1
      if [ "$cont_thr" -ge 0 ] && [ "${#pre}" -gt "$cont_thr" ]; then
        if [ "$has_key" -eq 1 ]; then
          WHY="unsupported YAML construct: key or quoted key on a plain-scalar continuation line"
          return 1
        fi
        if [[ $line =~ (^[[:space:]]*|:[[:space:]]+|-[[:space:]]+)[\|\>] ]]; then
          WHY="unsupported YAML construct: block scalar indicator on a plain-scalar continuation line"
          return 1
        fi
      else
        if [ "$has_key" -eq 0 ] && [ "$is_dash" -eq 0 ] && [[ ! $pend =~ :$ ]]; then
          WHY="unsupported YAML construct: bare scalar line outside a plain-scalar continuation"
          return 1
        fi
        cont_thr=-1
        if [ "$DEPTH" -eq 0 ] && [ "$blk" -lt 0 ] && [[ $cline != *: ]]; then
          if [ "$has_key" -eq 1 ]; then
            cont_thr=${#cpfx}
          elif [ "$is_dash" -eq 1 ]; then
            tpfx=${cpfx%"${cpfx##*[! ]}"}
            cont_thr=$((${#tpfx} - 1))
          else
            cont_thr=$((${#pre} - 1))
          fi
        fi
      fi
    elif [ "$had_depth" -gt 0 ]; then
      cont_thr=-1
    fi
    if [[ $line == "$QS"* ]]; then
      WHY="unsupported YAML construct: quoted top-level key"
      return 1
    fi
    rest=${line//$flow_sep/$'\n'}
    rest=${rest//: /$'\n'}
    while [[ $rest == *"$QS "* ]]; do rest=${rest//"$QS "/$QS}; done
    rest=${rest//"$QS:"/$'\n'}
    rest=${rest//"$QS"/$'\n'}
    rest=${rest#"${rest%%[![:space:]-]*}"}
    while IFS= read -r tok; do
      tok=${tok#"${tok%%[![:space:]]*}"}
      tok=${tok%"${tok##*[![:space:]]}"}
      tok=${tok%:}
      tok=${tok%"${tok##*[![:space:]]}"}
      if [ -n "$tok" ] && is_risky_scalar "$tok"; then
        WHY="unsupported YAML construct: plain scalar '$tok' matches a YAML 1.1 implicit type (quote it)"
        return 1
      fi
    done <<<"$rest"
  done <"$f"
  if [ "$DEPTH" -ne 0 ]; then
    WHY="unsupported YAML construct: unterminated flow collection"
    return 1
  fi
  return 0
}

# ---- main -----------------------------------------------------------------------
mapfile -t files < <(find "$root" -name '*.yaml' 2>/dev/null | tr '/' '\001' | sort | tr '\001' '/')

bad=0
n=0
declare -A listed_set=()
for f in "${files[@]}"; do
  WHY=""
  if ! check_document "$f"; then
    echo "check_recipe_argv_surface.sh: $f: $WHY" >&2
    exit 1
  fi
  if ! read_id "$f"; then
    echo "check_recipe_argv_surface.sh: $f: ${WHY:-no top-level id}" >&2
    exit 1
  fi
  NONSTR=0
  WHY=""
  if ! read_argv "$f"; then
    echo "check_recipe_argv_surface.sh: $f: ${WHY:-no argv sequence}" >&2
    exit 1
  fi
  if [ "$NONSTR" -ne 0 ]; then
    echo "check_recipe_argv_surface.sh: $f: argv holds a non-string item (the former checker crashed on it)" >&2
    exit 1
  fi
  if [ "${#ITEMS[@]}" -lt 1 ] || [ "${ITEMS[0]}" != apr ]; then
    echo "check_recipe_argv_surface.sh: $f: argv[0] is not apr" >&2
    exit 1
  fi
  if [ "${#ITEMS[@]}" -lt 2 ]; then
    echo "check_recipe_argv_surface.sh: $f: argv has no verb" >&2
    exit 1
  fi
  verb=${ITEMS[1]}

  help_rc=0
  helptext=$("$apr" "$verb" --help 2>/dev/null) || help_rc=$?
  if [ "$help_rc" -ne 0 ] || [ -z "$helptext" ]; then
    n=$((n + 1))
    bad=$((bad + 1))
    printf 'FAIL %s: `apr %s --help` failed (exit %d)\n' "$RID" "$verb" "$help_rc"
    continue
  fi
  listed_set=()
  while IFS= read -r flag; do
    if [ -n "$flag" ]; then
      listed_set[$flag]=1
    fi
  done < <(printf '%s\n' "$helptext" | grep -oE -- '--[a-z][a-z0-9-]*' || true)

  missing=()
  for ((i = 2; i < ${#ITEMS[@]}; i++)); do
    item=${ITEMS[i]}
    if [[ $item == --* ]] && [ -z "${listed_set[$item]+x}" ]; then
      missing+=("$item")
    fi
  done

  n=$((n + 1))
  if [ "${#missing[@]}" -gt 0 ]; then
    bad=$((bad + 1))
    list=""
    for m in "${missing[@]}"; do
      if [ -n "$list" ]; then
        list+=", "
      fi
      list+=$(quote_repr "$m")
    done
    printf 'FAIL %s: [%s] not in `apr %s --help`\n' "$RID" "$list" "$verb"
  else
    printf 'ok   %s\n' "$RID"
  fi
done

vout=$("$apr" --version 2>/dev/null || true; printf x)
vout=${vout%x}
if [ -z "$vout" ]; then
  echo "check_recipe_argv_surface.sh: apr --version printed nothing" >&2
  exit 1
fi
ver=${vout%%$'\n'*}
printf '%d recipe(s), %d failed, against %s\n' "$n" "$bad" "$ver"

if [ "$bad" -gt 0 ] || [ "$n" -eq 0 ]; then
  exit 1
fi
exit 0
