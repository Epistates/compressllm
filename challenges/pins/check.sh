#!/bin/sh
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
rustc --edition=2024 --test crates/compressllm-core/src/fold.rs -o "$dir/tests"
"$dir/tests" >&2
rustc --edition=2024 challenges/pins/evaluate.rs -o "$dir/measure"
"$dir/measure"
