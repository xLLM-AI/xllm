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
#include <memory>
#include <optional>

#include "core/runtime/worker_impl.h"

namespace xllm {

class LLMWorkerImpl : public WorkerImpl {
 public:
  LLMWorkerImpl(const ParallelArgs& parallel_args,
                const torch::Device& device,
                const runtime::Options& options,
                bool is_input_release_deferred = false);

  using WorkerImpl::init_model;
  bool init_model(ModelContext& context) override;

  static std::unique_ptr<LLMWorkerImpl> create_for_speculation(
      const ParallelArgs& parallel_args,
      const torch::Device& device,
      const runtime::Options& options,
      bool defer_input_release,
      std::function<void(ForwardInput&)> prepare_input,
      const ModelContext* target_context);

  void write_context_kv(const torch::Tensor& target_hidden,
                        const torch::Tensor& positions,
                        const torch::Tensor& slots,
                        const ModelParams& params);

#if defined(USE_NPU)
  void prepare_decode_graph_tasks(const DecodeGraphTaskSignal& signal,
                                  const Stream& signal_stream);
#endif

  std::optional<ForwardOutput> step(const ForwardInput& input) override;

  std::optional<ForwardOutput> execute_no_sync_on_stream(
      const ForwardInput& input,
      Stream& compute_stream,
      ForwardCompletion completion,
      const std::function<void()>& prepare_sampling = {}) override;

 protected:
  bool virtual_memory_sleep(MasterStatus master_status) override;

  std::optional<ForwardOutput> step_for_schedule_overlap(
      const ForwardInput& input,
      const std::function<void()>& prepare_sampling = {}) override;

 private:
  std::optional<ForwardOutput> step_internal(
      const ForwardInput& input,
      std::optional<ForwardCompletion> completion,
      const std::function<void()>& prepare_sampling);
};

}  // namespace xllm
