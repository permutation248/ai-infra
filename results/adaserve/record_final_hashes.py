import hashlib,json,subprocess
from pathlib import Path
b=Path('/root/autodl-tmp/ai-infra');o=b/'results/adaserve';src=b/'repos/AdaServe-Artifact-Evaluation/adaserve'
paths=[src/'build/inference/spec_infer/spec_infer',src/'build/libflexflow.so',o/'compatibility-observability.patch',o/'three_requests.json',o/'calibrated_latency.json',o/'final/requests.json',o/'final/events.json',o/'summary.json',b/'logs/adaserve/final.log',o/'Cargo.lock']
records={str(p.relative_to(b)):{'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()} for p in paths if p.is_file()}
(o/'final-artifact-hashes.json').write_text(json.dumps(records,indent=2)+'\n')
(o/'build-cxx-flags.txt').write_text((src/'build/CMakeFiles/flexflow.dir/flags.make').read_text())
print(json.dumps({'hashed_files':len(records)}))
