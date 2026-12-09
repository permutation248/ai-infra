#!/usr/bin/env python3
"""Fit the tiny smoke latency table to observed native AdaServe stage times.

This is a three-request configuration calibration, not a throughput or SLO study.
"""
import argparse,json,math,statistics
from collections import defaultdict
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('log',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
groups=defaultdict(list)
draft=[]
header=None
for line in a.log.read_text(errors='replace').splitlines():
    if '[ADASERVE_EVENT] ' in line:
        try:e=json.loads(line.split('[ADASERVE_EVENT] ',1)[1])
        except json.JSONDecodeError:continue
        if e['event']=='target_verify' and e['tokens']>0:
            groups[int(math.ceil(e['tokens']/128)*128)].append(e['elapsed_ms'])
    if line.startswith('| '):
        values=[x.strip() for x in line.strip().strip('|').split('|')]
        if 'SSM.Lat' in values and 'SSM.Stp' in values:
            header=values
        elif header and values[0].isdigit() and len(values)==len(header):
            row=dict(zip(header,values))
            try:
                n=float(row['SSM.Stp']);t=float(row['SSM.Lat'])
                if n>0 and t>0:draft.append(t/n*3)
            except ValueError:pass
assert groups, 'No measured target verification steps found'
assert draft, 'No measured draft stage timings found'
lat={'0':0.0}; provenance={'0':{'kind':'empty_batch'}}
for size in [128,256]:
    if groups[size]:
        lat[str(size)]=round(max(0.1,statistics.median(groups[size])),4)
        provenance[str(size)]={'kind':'measured_median','samples':len(groups[size]),'observed_ms':groups[size]}
    else:
        observed=min((k for k in groups if groups[k]),key=lambda k:abs(k-size))
        lat[str(size)]=round(max(0.1,statistics.median(groups[observed])*size/observed),4)
        provenance[str(size)]={'kind':'linear_extrapolation_for_unobserved_bin','from_bin':observed}
c={'latency_ms':lat,'baseline_ms':lat['128'],'draft_ms':round(statistics.median(draft),4),
   'source_log':str(a.log),'provenance':provenance,
   'scope':'Three-request native pipeline calibration. Reference SLO latency is measured target verification latency, not an independently benchmarked autoregressive baseline; no paper performance claim.'}
a.output.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(c,ensure_ascii=False))
