import hashlib,json,re,subprocess
from pathlib import Path
b=Path('/root/autodl-tmp/ai-infra')
n=b/'envs/adaserve-native-deps/nvidia/nccl'
h=(n/'include/nccl.h').read_text()
version='.'.join(re.search(r'#define NCCL_'+k+r'\s+(\d+)',h)[1] for k in ['MAJOR','MINOR','PATCH'])
files={str(p.relative_to(n)):{'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()} for p in [n/'include/nccl.h',n/'lib/libnccl.so.2']}
m={'package':'nvidia-nccl-cu12','version':version,'origin':'Copy of official NVIDIA wheel already installed in sibling PAT environment; own independent copy used at runtime','copied_from':str(b/'envs/pat/lib/python3.12/site-packages/nvidia/nccl'),'used_directory':str(n),'files':files,'runtime':'TP=1; NCCL compiled because the fixed AdaServe source unconditionally depends on communication_buffer and custom allreduce interfaces, not because multiple GPUs are required.'}
(b/'results/adaserve/nccl-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
p=b/'results/adaserve/environment.json'
e=json.loads(p.read_text());e['nccl']=version;e['nccl_manifest']='nccl-manifest.json';p.write_text(json.dumps(e,indent=2)+'\n')
print(json.dumps({'nccl':version,'bytes':files['lib/libnccl.so.2']['bytes']}))
