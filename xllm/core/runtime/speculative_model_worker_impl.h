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

#include <functional>

#include "core/runtime/llm_worker_impl.h"

namespace xllm {

class SpeculativeModelWorkerImpl final : public LLMWorkerImpl {
 public:
  SpeculativeModelWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             bool defer_input_release,
                             std::function<void(ForwardInput&)> prepare_input,
                             const ModelContext* target_context);

  using LLMWorkerImpl::init_model;
  bool init_model(ModelContext& context) override;
  bool owns_npu_parallel_input_prepare() const override { return false; }

 protected:
  void prepare_model_input(ForwardInput& input) override;
  bool can_prepare_without_compute_stream_wait() const override {
    return false;
  }

 private:
  std::function<void(ForwardInput&)> prepare_input_;
  const ModelContext* target_context_;
};

}  // namespace xllm
