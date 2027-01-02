#!/bin/sh
set -eu
# Only this standalone test executable links CUDA.
PATH="${HOME}/.cargo/bin:$PATH"
rustc --edition=2021 -D warnings -O "$(dirname "$0")/runner.rs" -o "${1:-runner}"
