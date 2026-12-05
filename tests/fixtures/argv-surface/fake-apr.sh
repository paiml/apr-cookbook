#!/bin/sh
# Fake apr for the argv-surface falsifier: --version, and `<verb> --help` lists four flags.
case $1 in
  --version) echo "apr 0.0.0-fixture" ;;
  nonexistent-verb) echo "error: unrecognized subcommand 'nonexistent-verb'" >&2; exit 2 ;;
  *) echo "  --input  --output  --verbose  --thinking" ;;
esac
