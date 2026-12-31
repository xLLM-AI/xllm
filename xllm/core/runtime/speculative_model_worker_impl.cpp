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

#include "core/runtime/speculative_model_worker_impl.h"

#include <utility>

namespace xllm {

SpeculativeModelWorkerImpl::SpeculativeModelWorkerImpl(
    const ParallelArgs& parallel_args,
    const torch::Device& device,
    const runtime::Options& options,
    bool defer_input_release,
    std::function<void(ForwardInput&)> prepare_input,
    const ModelContext* target_context)
    : LLMWorkerImpl(parallel_args, device, options, defer_input_release),
      prepare_input_(std::move(prepare_input)),
      target_context_(target_context) {}

bool SpeculativeModelWorkerImpl::init_model(ModelContext& context) {
  if (target_context_ != nullptr) {
    context.inherit_cache_tables(*target_context_);
  }
  return LLMWorkerImpl::init_model(context);
}

void SpeculativeModelWorkerImpl::prepare_model_input(ForwardInput& input) {
  prepare_input_(input);
}

}  // namespace xllm
