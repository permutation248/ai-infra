#!/bin/bash
set -euo pipefail
export CARGO_HOME=/root/autodl-tmp/ai-infra/envs/adaserve-cargo
export RUSTUP_HOME=/root/autodl-tmp/ai-infra/envs/adaserve-rustup
export PATH="$CARGO_HOME/bin:$PATH"
export CARGO_HTTP_TIMEOUT=60
cd /root/autodl-tmp/ai-infra/repos/AdaServe-Artifact-Evaluation/adaserve/deps/tokenizers-cpp/rust
cargo fetch
