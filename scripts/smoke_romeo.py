"""Three fixed complete Qwen3 forwards through RoMeo's actual CUDA mixed GEMM.

This is a functional smoke test. Fixed legal tiles skip performance autotuning;
numbers are not paper accuracy/performance reproduction or decode serving.
"""
import collections, hashlib, importlib, importlib.metadata, json, math, os, pathlib, subprocess, sys, time, traceback
BASE=pathlib.Path('/root/autodl-tmp/ai-infra')
REPO=BASE/'repos/RoMeo'; OUT=BASE/'results/romeo'; OUT.mkdir(parents=True,exist_ok=True)
(OUT/'summary.json').write_text(json.dumps({'status':'starting','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
sys.path.insert(0,str(REPO))
os.environ.update(NO_USE_FASTER_HADAMARD_TRANSFORM='1', QFACTORY_ARCH='80', QFACTORY_COMPILE_WORKERS='4', QFACTORY_CACHE_DIR=str(BASE/'cache/romeo/qfactory'), TRITON_CACHE_DIR=str(BASE/'cache/romeo/triton'), HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import torch, transformers
import eval as romeo_eval
from qfactory.linears.mixed_qlinear import OptMixedQLinear
from qfactory.jit.runtime import Runtime

FIXED={'NStage':[2], 'TileM':[128], 'TileN':[128], 'TileK':[128], 'WarpM':[64], 'WarpN':[64], 'WarpK':[128]}
gemm=importlib.import_module('qfactory.kernels.gemm_w4a4_mixed_precision')
gemm.generate_tunable_keys=lambda: FIXED
runtime_counts=collections.Counter(); return_codes=collections.Counter()
original_run=Runtime.run
def measured_run(self,*args):
    code=original_run(self,*args)
    runtime_counts[self.lib._name]+=1;return_codes[str(code)]+=1
    if code != 0: raise RuntimeError(f'QFactory launch failed {self.lib._name}: {code}')
    return code
Runtime.run=measured_run

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args],text=True).strip()
def main():
    torch.manual_seed(0);transformers.set_seed(0)
    args=romeo_eval.parse_args(['--model',str(BASE/'models/Qwen3-0.6B'),'--torch-dtype','bfloat16','--cuda-count','1','--batch-size','1','--a-bits','4','--w-bits','4','--rotate','hadamard','--mixed-precision','bitweaver','--threshold-policy','percentage','--activation-threshold','0.05','--weight-threshold','0.05','--qfactory-kernel'])
    tokenizer=transformers.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    source=BASE/'data/wikitext2-test.txt'
    ids=tokenizer(source.read_text(),return_tensors='pt').input_ids.flatten()[:6144]
    assert ids.numel()==6144
    blocks=ids.reshape(3,2048)
    torch.save(blocks,OUT/'input_ids.pt')
    report={'status':'running','scope':'full checkpoint -> BF16 load -> Hadamard rotation -> packed INT4 plus INT8 outliers -> complete 28-layer forward -> logits and cross-entropy, exactly three 2048-token blocks, batch 1',
      'not_claimed':['generation/HTTP serving','paper accuracy or speed reproduction','fully tuned tile search'],
      'max_iters':3,'sequence_length':2048,'batch_size':1,'args':vars(args),'fixed_smoke_kernel_config':FIXED,
      'source_commit':git('rev-parse','HEAD'),'submodules':git('submodule','status'),
      'versions':{x:importlib.metadata.version(x) for x in ['torch','transformers','triton','fast-hadamard-transform']},
      'device':torch.cuda.get_device_name(0),'cuda_runtime':torch.version.cuda,
      'dataset':{'source':'https://github.com/pytorch/examples/blob/main/word_language_model/data/wikitext-2/test.txt','sha256':sha(source),'selection':'first 6144 token IDs, split into 3 disjoint 2048-token blocks','input_ids_file_sha256':sha(OUT/'input_ids.pt')},
      'model_manifest':json.loads((BASE/'models/Qwen3-0.6B/download_manifest.json').read_text()),'samples':[]}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    print('SMOKE_CONFIG '+json.dumps({k:v for k,v in report.items() if k not in ['model_manifest']}),flush=True)
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter();model=romeo_eval.get_model(args,tokenizer);torch.cuda.synchronize()
    report['load_and_convert_seconds']=time.perf_counter()-started
    quantized=[]
    for layers in model.model.layers:
        for layer in layers:
            for name,m in layer.named_modules():
                if isinstance(m,OptMixedQLinear):
                    assert m.w.dtype == torch.uint8 and m.w_scale.dtype == torch.bfloat16
                    quantized.append({'module':name,'packed_weight_shape':list(m.w.shape),'weight_dtype':str(m.w.dtype),'weight_outliers':m.w_outliers})
    assert len(quantized)==28*7, len(quantized)
    report['quantized_linears']=len(quantized);report['quantized_layer_manifest']=quantized
    print(f'MODEL_CONVERTED quantized_linears={len(quantized)} seconds={report["load_and_convert_seconds"]:.3f}',flush=True)
    for i,block in enumerate(blocks):
        batch=block.unsqueeze(0).to('cuda');before=sum(runtime_counts.values());started=time.perf_counter()
        with torch.inference_mode():
            logits=model(batch).logits;torch.cuda.synchronize()
            forward_seconds=time.perf_counter()-started
            assert tuple(logits.shape)==(1,2048,model.config.vocab_size)
            assert torch.isfinite(logits).all().item()
            loss=torch.nn.functional.cross_entropy(logits[:,:-1].float().reshape(-1,model.config.vocab_size),batch[:,1:].reshape(-1)).item()
            next_ids=logits[0,-1].float().topk(5).indices.cpu().tolist()
            sample={'index':i,'input_sha256':hashlib.sha256(block.numpy().tobytes()).hexdigest(),'input_preview':tokenizer.decode(block[:70]),'input_tokens':2048,'scored_tokens':2047,'logits_shape':list(logits.shape),'finite_logits':True,'cross_entropy':loss,'perplexity':math.exp(loss),'forward_seconds_including_first_use_jit':forward_seconds,'qfactory_cuda_launches':sum(runtime_counts.values())-before,'last_position_top5_token_ids':next_ids,'last_position_top5_tokens':[tokenizer.decode([t]) for t in next_ids]}
            report['samples'].append(sample)
            print('SAMPLE_RESULT '+json.dumps(sample,ensure_ascii=False),flush=True)
            assert sample['qfactory_cuda_launches']>0
            del logits,batch
        (OUT/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    torch.cuda.synchronize()
    report.update(status='success',aggregate_perplexity=math.exp(sum(x['cross_entropy'] for x in report['samples'])/3),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),qfactory_cuda_launches=dict(runtime_counts),qfactory_return_codes=dict(return_codes),compiled_shared_objects=[str(p) for p in (BASE/'cache/romeo/qfactory').rglob('kernel.so')])
    assert len(report['samples'])==3 and report['compiled_shared_objects']
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('SMOKE_SUCCESS '+json.dumps({k:report[k] for k in ['status','aggregate_perplexity','quantized_linears','peak_allocated_bytes','peak_reserved_bytes','qfactory_return_codes']}),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        (OUT/'failure.txt').write_text(traceback.format_exc());raise
