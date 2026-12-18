#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python -m preferencefit.reference "${1:-examples/input.json}" "$work"
rustc --edition 2021 --test native/check.rs -o "$work/tests"
"$work/tests"
rustc --edition 2021 -O native/check.rs -o "$work/check"
"$work/check" < "$work/rows.tsv" > "$work/rust.tsv"
java native/Compare.java --test
java native/Compare.java "$work/python.tsv" "$work/rust.tsv"
go test ./cmd/batch
