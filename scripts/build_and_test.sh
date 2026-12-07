#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--disable-cuda" ]]; then
    export CURUST_ENABLE_CUDA=OFF
    echo "CuRust: CUDA disabled for this run."
fi

echo "Running Cargo workspace tests..."
cargo test --workspace

echo "Running hybrid_vector_ops example..."
cargo run -p curust-sdk --example hybrid_vector_ops
