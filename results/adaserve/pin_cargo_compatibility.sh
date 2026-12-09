#!/bin/bash
set -euo pipefail
export CARGO_HOME=/root/autodl-tmp/ai-infra/envs/adaserve-cargo
export RUSTUP_HOME=/root/autodl-tmp/ai-infra/envs/adaserve-rustup
export PATH="$CARGO_HOME/bin:$PATH"
cd /root/autodl-tmp/ai-infra/repos/AdaServe-Artifact-Evaluation/adaserve/deps/tokenizers-cpp/rust
cargo update -p unicode-segmentation --precise 1.12.0
cargo fetch --locked
cp Cargo.lock /root/autodl-tmp/ai-infra/results/adaserve/Cargo.lock
