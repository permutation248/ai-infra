#!/usr/bin/env python3
import json
from pathlib import Path
from tokenizers import Tokenizer

base=Path('/root/autodl-tmp/ai-infra')
tokenizer=Tokenizer.from_file(str(base/'models/qwen2.5-1.5b-instruct/tokenizer.json'))
prompts=[
 'Explain why caching the keys and values of previously processed tokens reduces computation during autoregressive language model decoding. Compare what changes between the prefill stage and the decode stage, and mention one memory cost. Answer in three short sentences.',
 'Write a concise Python function named clamp that takes three numbers x, low, and high, and returns x restricted to the inclusive interval from low to high. Add one example call and show its expected output. Return only Python code.',
 'An inference server has one large target language model and one small draft model. Describe the sequence of drafting, selecting candidate tokens, verifying candidates, and accepting tokens. Explain why the target model preserves output correctness. Answer in three numbered points.',
]
rows=[]
for prompt,slo in zip(prompts,[0.5,1.0,2.0]):
 formatted='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n'
 rows.append({'prompt':formatted,'input_length':len(tokenizer.encode(formatted,add_special_tokens=False).ids),
              'output_length':256,'slo_ratio':slo,'emission_time_ms':0.0})
path=base/'results/adaserve/three_requests.json'
path.write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps({'trace':str(path),'input_tokens':[r['input_length'] for r in rows], 'requests':len(rows)}))
