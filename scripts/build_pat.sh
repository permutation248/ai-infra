#!/usr/bin/env bash
set -Eeuo pipefail
B=/root/autodl-tmp/ai-infra
trap 'rc=$?; echo "$rc" > "$B/logs/pat/build.exit"' EXIT
export CUDA_HOME="$B/toolchains/pat-cuda"
export PATH="$B/envs/pat/bin:$CUDA_HOME/bin:$PATH"
export CUTLASS_ROOT="$B/toolchains/pat-cutlass"
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=4
export NVCC_THREADS=2
cd "$B/repos/PAT"
python - <<'PY'
from pathlib import Path
import json,shutil,importlib.util,zipfile
b=Path('/root/autodl-tmp/ai-infra')
site=Path(importlib.util.find_spec('vllm').origin).parent
backups=b/'results/pat/original-vllm-files'
original=zipfile.ZipFile(b/'wheels/vllm-0.9.0+cu126-cp38-abi3-manylinux1_x86_64.whl')
files=[]
for p in (b/'repos/PAT/plugin/vllm').rglob('*.py'):
    rel=p.relative_to(b/'repos/PAT/plugin/vllm')
    dest=site/rel
    old=backups/rel
    wheel_path='vllm/'+str(rel)
    if wheel_path in original.namelist():
        old.parent.mkdir(parents=True,exist_ok=True)
        old.write_bytes(original.read(wheel_path))
    elif old.exists():
        old.unlink()
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,dest)
    files.append(str(rel))
(b/'results/pat/overlay-files.json').write_text(json.dumps(files,indent=2)+'\n')
print('PAT overlay:',site,files)
PY
python -m pip wheel . --no-build-isolation --no-deps --no-cache-dir -w "$B/wheels"
python -m pip install "$B/wheels"/prefix_attn-0.1.1-*.whl --no-deps --force-reinstall
cd "$B"
python - <<'PY'
import prefix_attn, torch, vllm
print('PAT extension:',prefix_attn.__file__)
print('Versions:',torch.__version__,torch.version.cuda,vllm.__version__)
PY
git -C "$B/repos/PAT" rev-parse HEAD > "$B/results/pat/source-commit.txt"
git -C "$B/repos/PAT" diff > "$B/results/pat/source.patch"
python -m pip freeze > "$B/results/pat/requirements.freeze.txt"
