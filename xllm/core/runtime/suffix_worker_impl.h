/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <unordered_set>

#include "core/framework/speculative/suffix_decoding_cache.h"
#include "runtime/speculative_worker_impl.h"

namespace xllm {

// Suffix-based speculative decoding worker.
// Uses a suffix tree cache to generate draft tokens from previously seen
// patterns, without requiring a separate draft model.
template <typename TargetInput>
class SuffixWorkerImpl : public SpeculativeWorkerImpl<TargetInput> {
 public:
  SuffixWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options);

  ~SuffixWorkerImpl() override = default;

 protected:
  using SpeculativeWorkerImpl<TargetInput>::compute_stream_;
  using SpeculativeWorkerImpl<TargetInput>::device_;
  using SpeculativeWorkerImpl<TargetInput>::options_;
  using SpeculativeWorkerImpl<TargetInput>::enable_schedule_overlap;
  using SpeculativeWorkerImpl<TargetInput>::finalize_step_output;
  using SpeculativeWorkerImpl<TargetInput>::prepare_validate_inputs;
  using SpeculativeWorkerImpl<TargetInput>::run_target_forward;

  bool prepare_model_decode_continuation(
      TargetInput& inputs,
      const ForwardOutput& prior_output) override;

  std::optional<ForwardOutput> step_prefill(const TargetInput& input) override;
  std::optional<ForwardOutput> step_decode(const TargetInput& inputs) override;
  std::optional<ForwardOutput> step_empty(const TargetInput& inputs) override;

 private:
  SuffixDecodingCache suffix_cache_;
  std::unordered_set<std::string> suffix_active_decode_req_ids_;
};
}  // namespace xllm
