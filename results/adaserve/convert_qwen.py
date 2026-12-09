#!/usr/bin/env python3
"""Export Qwen2 checkpoints in AdaServe's original FP16 raw-weight format.

Equivalent mapping: FlexFlowLLAMA.convert_hf_weight_name and the C++ FileDataLoader at the pinned flexllm-aec commit.
No FlexFlow runtime or second native build is needed for this data conversion.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def export(model_id, source_root, output_root, offline=False):
    local = source_root / model_id.split('/')[-1].lower()
    if not offline:
        snapshot_download(repo_id=model_id, local_dir=str(local), allow_patterns=[
            '*.safetensors', '*.json', '*.txt', '*.model',
        ])
    cfg = json.loads((local / 'config.json').read_text())
    assert cfg['architectures'] == ['Qwen2ForCausalLM'], cfg['architectures']
    key = model_id.lower()
    config_dir = output_root / 'configs' / key
    tokenizer_dir = output_root / 'tokenizers' / key
    weight_dir = output_root / 'weights' / key / 'half-precision'
    for d in [config_dir, tokenizer_dir, weight_dir]:
        d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local / 'config.json', config_dir / 'config.json')
    for name in ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                 'added_tokens.json', 'vocab.json', 'merges.txt', 'tokenizer.model']:
        if (local / name).is_file():
            shutil.copyfile(local / name, tokenizer_dir / name)

    index = local / 'model.safetensors.index.json'
    if index.exists():
        weight_map = json.loads(index.read_text())['weight_map']
        shards = sorted(set(weight_map.values()))
    else:
        shards = [x.name for x in local.glob('*.safetensors')]
    assert shards, f'No safetensor weights in {local}'
    manifest = {'model_id': model_id, 'format': 'raw FP16 row-major, original AdaServe mapping',
                'source_directory': str(local), 'weights': {}}
    for shard in shards:
        with safe_open(str(local / shard), framework='pt', device='cpu') as src:
            for name in src.keys():
                dest_name = name.replace('model.', '')
                tensor = src.get_tensor(name).to(dtype=torch.float16).contiguous()
                out = weight_dir / dest_name
                tensor.numpy().tofile(str(out))
                assert out.stat().st_size == tensor.numel() * 2
                manifest['weights'][dest_name] = {
                    'source': name, 'shape': list(tensor.shape),
                    'bytes': out.stat().st_size,
                }
    if 'lm_head.weight' not in manifest['weights']:
        assert cfg.get('tie_word_embeddings', False)
        src, dst = weight_dir / 'embed_tokens.weight', weight_dir / 'lm_head.weight'
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        manifest['weights']['lm_head.weight'] = {
            **manifest['weights']['embed_tokens.weight'],
            'source': 'model.embed_tokens.weight (tied lm_head)',
        }
    expected = {'embed_tokens.weight', 'lm_head.weight', 'norm.weight'}
    for i in range(cfg['num_hidden_layers']):
        prefix = f'layers.{i}.'
        expected.update(prefix + n for n in [
            'input_layernorm.weight', 'post_attention_layernorm.weight',
            'self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
            'self_attn.q_proj.bias', 'self_attn.k_proj.bias', 'self_attn.v_proj.bias',
            'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight',
            'mlp.down_proj.weight',
        ])
    assert expected <= manifest['weights'].keys(), sorted(expected - manifest['weights'].keys())
    manifest['tokenizer_sha256'] = hashlib.sha256((tokenizer_dir / 'tokenizer.json').read_bytes()).hexdigest()
    manifest['weight_bytes'] = sum(x['bytes'] for x in manifest['weights'].values())
    manifest_path = output_root / ('conversion-' + model_id.replace('/', '--') + '.json')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'model': model_id, 'weight_bytes': manifest['weight_bytes'],
                      'manifest': str(manifest_path), 'status': 'converted'}, ensure_ascii=False), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('model_ids', nargs='+')
    args = parser.parse_args()
    manifests = [export(m, args.source_root, args.output_root, args.offline) for m in args.model_ids]
    assert len({m['tokenizer_sha256'] for m in manifests}) == 1, 'Target/draft tokenizer mismatch'
