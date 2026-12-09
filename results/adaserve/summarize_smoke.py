#!/usr/bin/env python3
import argparse,collections,hashlib,json,subprocess
from pathlib import Path
from tokenizers import Tokenizer
p=argparse.ArgumentParser();p.add_argument('--run-label',default='final');a=p.parse_args()
base=Path('/root/autodl-tmp/ai-infra');out=base/'results/adaserve';run=out/a.run_label
log=base/f'logs/adaserve/{a.run_label}.log';text=log.read_text(errors='replace');events=[]
for line in text.splitlines():
    if '[ADASERVE_EVENT] ' in line:
        try:events.append(json.loads(line.split('[ADASERVE_EVENT] ',1)[1]))
        except json.JSONDecodeError:pass
counts=collections.Counter(e['event'] for e in events)
outputs=json.loads((run/'requests.json').read_text())
tok=Tokenizer.from_file(str(base/'models/qwen2.5-1.5b-instruct/tokenizer.json'))
for r in outputs:
    # Native completion uses isPrefixAndRemove; the verified build ends with -UNDEBUG.
    r['generated_tokens']=r['output_tokens']
    r['generated_text']=tok.decode(r['generated_tokens'],skip_special_tokens=True)
completed=[e for e in events if e['event']=='request_complete'];guids={r['guid'] for r in outputs}
by_guid={str(g):{'slo_selected_tokens':sum(e['selected_tokens'] for e in events if e['event']=='slo_selected' and e['guid']==g),'verified_committed_tokens':sum(e['committed_tokens'] for e in events if e['event']=='verified_tokens' and e['guid']==g),'slo_selection_events':sum(e['event']=='slo_selected' and e['guid']==g for e in events if 'guid' in e),'max_committed_in_one_step':max([e['committed_tokens'] for e in events if e['event']=='verified_tokens' and e['guid']==g]+[0])} for g in guids}
trace=json.loads((out/'three_requests.json').read_text());expected={r['prompt']:r['slo_ratio'] for r in trace}
exitcode=int((base/f'logs/adaserve/{a.run_label}.exitcode').read_text())
required=['draft_speculate','select_tree','allocate_slo','allocate_goodput','target_verify','request_complete','slo_selected','verified_tokens']
review_path=run/'manual_review.json';review=json.loads(review_path.read_text()) if review_path.exists() else {}
checks={'exit_zero':exitcode==0,'three_outputs':len(outputs)==3 and len(guids)==3,
        'requests_match_exact_trace_and_slo':len(outputs)==len(expected) and {r['input_text'] for r in outputs}==set(expected) and all(r['slo_ratio']==expected[r['input_text']] for r in outputs),
        'nonempty_generated_tokens':all(r['generated_tokens'] and r['generated_text'].strip() for r in outputs),
        'all_core_stages_observed':all(counts[x]>0 for x in required),
        'three_completed_requests':len(completed)==3 and {e['guid'] for e in completed}==guids,
        'each_request_has_draft_and_target_steps':len(completed)==3 and all(e['llm_steps']>0 and e['ssm_steps']>0 for e in completed),
        'slo_selection_chose_real_tokens':sum(x['slo_selected_tokens'] for x in by_guid.values())>0,
        'each_request_has_slo_selection':all(x['slo_selection_events']>0 for x in by_guid.values()),
        'each_request_has_verified_commit':all(x['max_committed_in_one_step']>=2 for x in by_guid.values()),
        'at_least_one_draft_token_accepted':any(x['max_committed_in_one_step']>=3 for x in by_guid.values()),
        'clean_native_shutdown':'----------inference finished--------------' in text,
        'manually_reviewed_readable_and_relevant':review.get('passed') is True and review.get('requests_sha256')==hashlib.sha256((run/'requests.json').read_bytes()).hexdigest()}
source=base/'repos/AdaServe-Artifact-Evaluation/adaserve'
commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
patch=subprocess.check_output(['git','-C',str(source),'diff','--ignore-submodules=dirty'],text=True)
(out/'compatibility-observability.patch').write_text(patch);(run/'events.json').write_text(json.dumps(events,indent=2)+'\n')
summary={'status':'passed' if all(checks.values()) else 'failed','project':'AdaServe','checks':checks,
         'source_repository':'https://github.com/flexflow/flexflow-serve','source_commit':commit,
         'target_model':'Qwen/Qwen2.5-1.5B-Instruct','draft_model':'Qwen/Qwen2.5-0.5B-Instruct',
         'hardware':'single NVIDIA A800 80GB PCIe','precision':'FP16','tensor_parallelism':1,
         'event_counts':dict(counts),'per_request_event_evidence':by_guid,'requests':outputs,'completion_evidence':completed,
         'log_path':str(log),'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest(),
         'patch_path':str(out/'compatibility-observability.patch'),'manual_review':review,
         'scope':'Three distinct real requests; native draft/tree selection/SLO allocation/target verification/termination. Small calibration pass uses the same three requests. No paper-scale performance reproduction.'}
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'status':summary['status'],'checks':checks,'event_counts':dict(counts)},ensure_ascii=False))
raise SystemExit(0 if all(checks.values()) else 1)
