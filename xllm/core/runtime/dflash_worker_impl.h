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

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/speculative/embedding_cache.h"
#include "core/kv_cache/transfer/kv_transfer.h"
#include "core/util/tensor_helper.h"
#include "framework/model/model_args.h"
#include "runtime/draft_model_spec_worker_impl.h"

namespace xllm {

class DFlashWorkerImpl : public DraftModelSpecWorkerImpl<LlmForwardInput> {
 public:
  DFlashWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options);

  ~DFlashWorkerImpl() override;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 protected:
  std::optional<ForwardOutput> step_prefill(
      const LlmForwardInput& input) override;

  std::optional<ForwardOutput> step_decode(
      const LlmForwardInput& input) override;

  std::optional<ForwardOutput> step_empty(
      const LlmForwardInput& input) override;

  virtual std::optional<ForwardOutput> run_draft_and_verify(
      const LlmForwardInput& input);

  virtual std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const LlmForwardInput& input,
      LlmForwardInput& validate_input,
      LlmForwardInput& draft_forward_input);

  ForwardOutput run_target_forward(const torch::Tensor& draft_token_ids,
                                   LlmForwardInput& validate_input,
                                   LlmForwardInput& target_forward_input);
  std::optional<ForwardOutput> finalize_verify(const LlmForwardInput& input,
                                               ForwardOutput target_output,
                                               SampleOutput val_output);

  virtual bool prepare_draft_padding_tokens(LlmForwardInput& query_input);
  virtual torch::Tensor build_draft_logits_indices(int32_t num_requests) const;

  void prepare_query_inputs(LlmForwardInput& query_input);
  void prepare_validate_inputs(const LlmForwardInput& input,
                               LlmForwardInput& validate_input);

 private:
  bool prepare_draft_metadata(LlmForwardInput& query_input);

  void write_context_kv(const LlmForwardInput& input,
                        const torch::Tensor& context_hidden,
                        const torch::Tensor& positions_device,
                        const torch::Tensor& new_cache_slots_device);

 protected:
  torch::Tensor anchor_token_ids(const LlmForwardInput& input) const;

  int64_t expected_context_hidden_size_ = 0;
  // Whether the target model owns recurrent (linear attention) layers.
  bool target_is_hybrid_recurrent_ = false;

 private:
  CachedDeviceIndices draft_logits_indices_;
};

}  // namespace xllm
