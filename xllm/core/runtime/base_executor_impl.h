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

#include <torch/types.h>

#include <memory>
#include <vector>

#include "core/runtime/executor_impl.h"
#include "core/runtime/executor_impl_factory.h"

namespace xllm {

class EncoderCache;

class BaseExecutorImpl final : public ExecutorImpl {
 public:
  BaseExecutorImpl(CausalLM* model,
                   const ModelArgs& args,
                   const torch::Device& device,
                   const runtime::Options& options);

  ~BaseExecutorImpl() override;

  ModelOutput run(const torch::Tensor& tokens,
                  const torch::Tensor& positions,
                  std::vector<KVCache>& kv_caches,
                  ModelParams& params) override;

  ModelOutput run_multimodal(const torch::Tensor& tokens,
                             const torch::Tensor& positions,
                             std::vector<KVCache>& kv_caches,
                             ModelParams& params,
                             MMBatchData& mm_data) override;

  void prepare_graph_input(const torch::Tensor& tokens,
                           const torch::Tensor& positions,
                           std::vector<KVCache>& kv_caches,
                           ModelParams& params) override;
  void set_dp_process_group(ProcessGroup* group) override;
  void clear_multimodal_cache() override;

 private:
  ModelOutput run_impl(const torch::Tensor& tokens,
                       const torch::Tensor& positions,
                       std::vector<KVCache>& kv_caches,
                       ModelParams& params,
                       MMBatchData* mm_data);

  torch::Tensor decode_positions(const torch::Tensor& positions) const;

  CausalLM* model_;
  bool multimodal_;
  bool use_mrope_;
  bool enable_decode_graph_;
  std::unique_ptr<ExecutorImpl> graph_executor_;
  std::unique_ptr<EncoderCache> encoder_cache_;
};

REGISTER_EXECUTOR("llm", BaseExecutorImpl);
// Native extensions can override either registration independently.
REGISTER_EXECUTOR("vlm", BaseExecutorImpl);

}  // namespace xllm
