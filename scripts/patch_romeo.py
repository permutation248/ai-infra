from pathlib import Path
repo=Path('/root/autodl-tmp/ai-infra/repos/RoMeo')
p=repo/'eval.py';s=p.read_text()
s=s.replace('\nimport lm_eval\n','\n').replace('\nfrom lm_eval.models.huggingface import HFLM\n','\n')
if '    from lm_eval.models.huggingface import HFLM' not in s:
    s=s.replace('def eval_zero_shot(model, tokenizer, dataset_name, batch_size):\n', 'def eval_zero_shot(model, tokenizer, dataset_name, batch_size):\n    import lm_eval\n    from lm_eval.models.huggingface import HFLM\n')
p.write_text(s)
p=repo/'hadamard_utils.py';s=p.read_text()
s=s.replace('\nimport faster_hadamard_transform\n','\nif os.getenv("NO_USE_FASTER_HADAMARD_TRANSFORM") is None:\n    import faster_hadamard_transform\n')
p.write_text(s)
p=repo/'qfactory/jit/compiler.py';s=p.read_text().replace('ThreadPoolExecutor(max_workers=64)','ThreadPoolExecutor(max_workers=int(os.getenv("QFACTORY_COMPILE_WORKERS", "4")))');p.write_text(s)
p=repo/'qlinear.py';s=p.read_text().replace('@torch._dynamo.disable\nclass ', 'class ');p.write_text(s)
p=repo/'third_party/fast-hadamard-transform/setup.py';s=p.read_text()
if '# Smoke build targets' not in s:
    start=s.index('    if bare_metal_version <= Version("12.9"):')
    end=s.index('    # HACK:',start)
    s=s[:start]+'    # Smoke build targets the allocated A800 only.\n    cc_flag = ["-gencode", "arch=compute_80,code=sm_80"]\n\n'+s[end:]
p.write_text(s)
