#!/bin/bash
set -euo pipefail
export PATH=/root/autodl-tmp/ai-infra/envs/adaserve/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/ai-infra/repos/AdaServe-Artifact-Evaluation
git submodule update --init --depth 1 adaserve
cd adaserve
test "$(git rev-parse HEAD)" = '7f07ba2bf98c505c86dd4c1bacb6384454fa37a5'
git submodule update --init --depth 1 deps/legion deps/variant deps/optional deps/json deps/tokenizers-cpp deps/flashinfer deps/raft
cd deps/tokenizers-cpp
git submodule update --init --recursive --depth 1
