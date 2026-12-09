#!/usr/bin/env python3
"""Read-only deployment and smoke-test status."""
import json, pathlib, subprocess
base = pathlib.Path('/root/autodl-tmp/ai-infra')
for name, repo in [('pat','PAT'),('romeo','RoMeo'),('adaserve','AdaServe-Artifact-Evaluation')]:
    print('\n' + name.upper())
    root=base/'repos'/repo
    if (root/'.git').exists():
        p=subprocess.run(['git','-C',str(root),'rev-parse','--short','HEAD'],text=True,capture_output=True)
        print('source:',p.stdout.strip() or 'checkout incomplete')
    else: print('source: preparing')
    summary=base/'results'/name/'summary.json'
    if summary.exists():
        try:
            data=json.loads(summary.read_text())
            print('result:',data.get('status',data.get('passed','in progress')))
            samples=data.get('samples',[])
            print('samples:',len(samples) if isinstance(samples,list) else samples)
        except (ValueError,OSError): print('result: being written')
    else: print('result: not verified yet')
    for log in sorted((base/'logs'/name).glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:2]:
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-1600)); raw=f.read().decode(errors='replace')
        lines=[l for l in raw.replace('\r','\n').splitlines() if l.strip()]
        print('log:',log.relative_to(base))
        for line in lines[-2:]: print(' ',line[-220:])
print('\nGPU / data disk')
subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'])
subprocess.run(['df','-h',str(base)])
