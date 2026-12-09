from pathlib import Path
p=Path('/root/autodl-tmp/ai-infra/repos/AdaServe-Artifact-Evaluation/adaserve/inference/spec_infer/spec_infer.cc')
s=p.read_text();old='''  // Qwen2.5-Instruct uses config.eos_token_id (151645), not bos (151643).
  // Preserve the model's declared EOS so real requests terminate correctly.
''';assert s.count(old)==1
s=s.replace(old,'''  // Qwen2.5-Instruct generation_config declares both im_end (151645) and
  // endoftext (151643). Keep config.eos_token_id and include endoftext too.
  if (qwen) {
    model_metadata.eos_token_ids.push_back(model_metadata.bos_token_id);
  }
''');p.write_text(s)
