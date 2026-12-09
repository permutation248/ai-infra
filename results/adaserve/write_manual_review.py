import datetime,hashlib,json
from pathlib import Path
b=Path('/root/autodl-tmp/ai-infra/results/adaserve');p=b/'final/requests.json'
rows=json.loads(p.read_text());assert [len(x['output_tokens']) for x in rows]==[81,166,256]
review={'passed':True,'reviewed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'requests_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'criterion':'All three generated outputs are readable, in the requested language, and topically related to their inputs; this is a model-loading/pipeline sanity check, not a model-quality or factual-accuracy benchmark.','requests':[
{'guid':1000000,'readable':True,'related':True,'note':'Complete answer about avoiding repeated KV computation and memory cost. It uses four sentences instead of the requested three.'},
{'guid':1000001,'readable':True,'related':True,'note':'Complete Python clamp implementation and examples; max(low, min(x, high)) is the intended operation.'},
{'guid':1000002,'readable':True,'related':True,'note':'Readable answer discusses draft, selection, verification, and acceptance, but the small model describes verification imprecisely and gives four points rather than three. It reaches the 256-token limit and ends mid-sentence. No claim is made that this generated explanation is technically correct.'}]}
(b/'final/manual_review.json').write_text(json.dumps(review,indent=2)+'\n')
parts=['# AdaServe: three real generated outputs','These are raw model outputs from the final native pipeline smoke test. They are evidence that real generation occurred, not authoritative explanations of speculative decoding. The third response is truncated at the configured token limit and has factual inaccuracies.']
for i,r in enumerate(rows,1):parts.extend([f'## Request {i} (GUID {r["guid"]}, {len(r["output_tokens"])} generated tokens)',r['output_text']])
(b/'final/generated_outputs.md').write_text('\n\n'.join(parts)+'\n')
