/* Copyright 2026 The xLLM Authors.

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

#include <pybind11/pybind11.h>
#include <torch/types.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

#include "common/macros.h"
#include "core/kv_cache/layout/kv_shard_layout.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "executor_impl_factory.h"
#include "framework/model/causal_lm.h"
#include "framework/model/model_params.h"
#include "runtime/executor_impl.h"
#include "runtime/options.h"

namespace xllm {

class PyCausalLM;
class EncoderCache;

class __attribute__((visibility("hidden"))) PyExecutorImpl final
    : public ExecutorImpl {
 public:
  PyExecutorImpl(CausalLM* model,
                 const ModelArgs& args,
                 const torch::Device& device,
                 const runtime::Options& options);

  ~PyExecutorImpl() override;
  void clear_multimodal_cache() override;

  void set_draft(PyExecutorImpl& draft);
  std::vector<torch::Tensor> draft_forward(const torch::Tensor& query,
                                           const torch::Tensor& hidden,
                                           const SamplingParameters& params);
  SampleOutput target_forward(const torch::Tensor& hidden,
                              const SamplingParameters& params,
                              const std::vector<torch::Tensor>& proposal = {});
  void draft_extend(const ForwardInput& input,
                    const torch::Tensor& hidden,
                    const torch::Tensor& positions,
                    const torch::Tensor& accepted);
  void bind_draft_cache(const std::vector<KVCache>& caches);
  SampleOutput run(const torch::Tensor& tokens,
                   const torch::Tensor& positions,
                   std::vector<KVCache>& kv_caches,
                   ModelParams& params,
                   const SamplingParameters& sampling,
                   const ForwardInput* draft) override;

  ModelOutput run(const torch::Tensor& tokens,
                  const torch::Tensor& positions,
                  std::vector<KVCache>& kv_caches,
                  ModelParams& params) override;

  void prepare_graph_input(const torch::Tensor& tokens,
                           const torch::Tensor& positions,
                           std::vector<KVCache>& kv_caches,
                           ModelParams& params) override;

 private:
  template <typename Output>
  Output execute(const torch::Tensor& tokens,
                 const torch::Tensor& positions,
                 std::vector<KVCache>& kv_caches,
                 ModelParams& params,
                 const SamplingParameters* sampling = nullptr,
                 const ForwardInput* draft = nullptr);

  // Caller holds the GIL.
  void bind_kv_caches(const std::vector<KVCache>& kv_caches);
  // Builds this step's attention metadata, or takes the one the params carry.
  std::shared_ptr<layer::AttentionMetadata> resolve_attn_metadata(
      const ModelParams& params);
  // Takes the metadata a prepare built for this batch, or builds one.
  std::shared_ptr<layer::AttentionMetadata> claim_attn_metadata(
      const ModelParams& params);

  PyCausalLM* py_causal_lm_;
  torch::Device device_;
  bool enable_mla_ = false;
  bool layerwise_split_;
  bool context_parallel_;
  const int32_t dummy_tokens_;
  std::optional<KVShardLayout> kv_shard_layout_;

  pybind11::object py_executor_;
  PyExecutorImpl* draft_ = nullptr;
  std::atomic<bool> prepares_graph_input_{false};
  // The prepare thread writes this for the batch the compute thread then runs.
  std::mutex prepared_metadata_mutex_;
  std::shared_ptr<layer::AttentionMetadata> prepared_attn_metadata_;
  int64_t prepared_batch_id_ = -1;
  bool supports_layerwise_kv_load_ = false;
  std::unique_ptr<EncoderCache> encoder_cache_;
  bool kv_bound_ = false;
};

REGISTER_EXECUTOR("python", PyExecutorImpl);

}  // namespace xllm
