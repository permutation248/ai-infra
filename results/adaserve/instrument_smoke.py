#!/usr/bin/env python3
"""Add machine-readable smoke evidence and honor Qwen's configured EOS.

No changes to tree generation, SLO allocation, selection, or verification.
Apply once to the pinned AdaServe source; preserve `git diff` as provenance.
"""
import argparse
from pathlib import Path

def replace_one(s, old, new):
    assert s.count(old)==1, (old[:120],s.count(old))
    return s.replace(old,new)

p=argparse.ArgumentParser()
p.add_argument('repository',type=Path)
a=p.parse_args()
runner=a.repository/'inference/spec_infer/spec_infer.cc'
s=runner.read_text()
s=replace_one(s, '''  if (qwen) {
    model_metadata.eos_token_ids.clear();
    model_metadata.eos_token_ids.push_back(model_metadata.bos_token_id);
  }
''', '''  // Qwen2.5-Instruct uses config.eos_token_id (151645), not bos (151643).
  // Preserve the model's declared EOS so real requests terminate correctly.
''')
s=replace_one(s, '    // output generation results as json\n', '''    // Smoke audit: persist the actual completed requests, without changing inference.
    if (!file_paths.output_file_path.empty()) {
      json smoke_results = json::array();
      for (auto const &r : results) {
        smoke_results.push_back({{"guid", r.guid}, {"input_text", r.input_text},
          {"output_text", r.output_text}, {"input_tokens", r.input_tokens},
          {"output_tokens", r.output_tokens}, {"slo_ratio", r.slo_ratio},
          {"emission_time_ms", r.emission_time_ms}, {"decoding_steps", r.decoding_steps}});
      }
      std::ofstream out(file_paths.output_file_path + ".json");
      out << smoke_results.dump(2) << std::endl;
    }
    // output generation results as json
''')
runner.write_text(s)

manager=a.repository/'src/runtime/request_manager.cc'
s=manager.read_text()
s=replace_one(s, 'int RequestManager::prune_token_tree(int budget, int batch_size) {\n', '''int RequestManager::prune_token_tree(int budget, int batch_size) {
  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "select_tree"},
    {"budget", budget}, {"batch_size", batch_size},
    {"active_requests", num_available_requests}}).dump() << std::endl;
''')
s=replace_one(s, '''                                           int num_req_with_slo) {
  Request &request = all_requests[guid];
''', '''                                           int num_req_with_slo) {
  Request &request = all_requests[guid];
  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "allocate_slo"},
    {"guid", guid}, {"budget", budget}, {"needed_tokens", num_tokens_to_decode},
    {"slo_ms", get_slo_constraint(request)}}).dump() << std::endl;
''')
s=replace_one(s, 'void RequestManager::add_tokens_toward_goodput(int &budget) {\n', '''void RequestManager::add_tokens_toward_goodput(int &budget) {
  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "allocate_goodput"},
    {"remaining_budget", budget}}).dump() << std::endl;
''')
s=replace_one(s, '''void RequestManager::update_llm_verify_results(
    InferenceResult const &llm_verify_result) {
''', '''void RequestManager::update_llm_verify_results(
    InferenceResult const &llm_verify_result) {
  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "target_verify"},
    {"active_requests", num_available_requests},
    {"tokens", profiling.tokens_in_verification_per_step.empty() ? 0 : profiling.tokens_in_verification_per_step.back()},
    {"elapsed_ms", (Realm::Clock::current_time_in_microseconds() - profiling.llm_step_start) * 1e-3}}).dump() << std::endl;
''')
s=replace_one(s, '''bool RequestManager::update_ssm_inference_results(
    InferenceResult const &ssm_inference_result) {
''', '''bool RequestManager::update_ssm_inference_results(
    InferenceResult const &ssm_inference_result) {
  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "draft_speculate"},
    {"step", current_ssm_step}, {"active_requests", num_available_requests}}).dump() << std::endl;
''')
s=replace_one(s, '  trigger_request_completion_future(guid);\n', '''  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "request_complete"},
    {"guid", guid}, {"output_tokens", request_generation_results[guid].output_tokens.size()},
    {"llm_steps", profiling_requests[guid].llm_decoding_steps},
    {"ssm_steps", profiling_requests[guid].ssm_decoding_steps},
    {"eos", !request.tokens.empty() && is_eos_token(request.tokens.back())},
    {"slo_attained", request.attained}}).dump() << std::endl;
  trigger_request_completion_future(guid);
''')
manager.write_text(s)
print('Applied smoke observability and Qwen Instruct EOS compatibility patch.')
