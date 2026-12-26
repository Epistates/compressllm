#!/bin/sh
set -eu
cargo test --quiet --locked --offline --target-dir target -p compressllm-core --test recovery >&2
cargo run --quiet --locked --offline --target-dir target -p compressllm-core --example recovery_rank
