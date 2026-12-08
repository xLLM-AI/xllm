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
#include "runtime/draft_model_spec_worker_impl.h"

namespace xllm {

template <typename TargetInput>
class DFlashWorkerImpl : public DraftModelSpecWorkerImpl<TargetInput> {
 public:
  DFlashWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options);

  ~DFlashWorkerImpl() override;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 protected:
  using DraftModelSpecWorkerImpl<TargetInput>::compute_stream_;
  using DraftModelSpecWorkerImpl<TargetInput>::context_;
  using DraftModelSpecWorkerImpl<TargetInput>::device_;
  using DraftModelSpecWorkerImpl<TargetInput>::draft_impl_;
  using DraftModelSpecWorkerImpl<TargetInput>::draft_vocab_;
  using DraftModelSpecWorkerImpl<TargetInput>::embedding_cache_;
  using DraftModelSpecWorkerImpl<TargetInput>::impl_;
  using DraftModelSpecWorkerImpl<TargetInput>::kv_transfer_;
  using DraftModelSpecWorkerImpl<TargetInput>::options_;
  using DraftModelSpecWorkerImpl<TargetInput>::parallel_args_;
  using DraftModelSpecWorkerImpl<TargetInput>::prepare_stream_;
  using DraftModelSpecWorkerImpl<TargetInput>::drain_pending_execution;
  using DraftModelSpecWorkerImpl<TargetInput>::finalize_step_output;
  using DraftModelSpecWorkerImpl<TargetInput>::maybe_broadcast_spec_tokens;
  using DraftModelSpecWorkerImpl<TargetInput>::prepare_verify_token_ids;
  using DraftModelSpecWorkerImpl<TargetInput>::read_accepted_prefix_lengths;
  using DraftModelSpecWorkerImpl<TargetInput>::run_draft_forward;
  using DraftModelSpecWorkerImpl<TargetInput>::step_no_sync;
  using DraftModelSpecWorkerImpl<TargetInput>::update_decode_step_input;

  void prepare_target_input(TargetInput& input) override;

  std::optional<ForwardOutput> step_prefill(const TargetInput& input) override;

  std::optional<ForwardOutput> step_decode(const TargetInput& input) override;

  std::optional<ForwardOutput> step_empty(const TargetInput& input) override;

  virtual std::optional<ForwardOutput> run_draft_and_verify(
      const TargetInput& input);

  virtual std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const TargetInput& input,
      TargetInput& validate_input,
      LlmForwardInput& draft_forward_input);

  ForwardOutput run_target_forward(const torch::Tensor& draft_token_ids,
                                   TargetInput& validate_input,
                                   TargetInput& target_forward_input);
  std::optional<ForwardOutput> finalize_verify(const TargetInput& input,
                                               ForwardOutput target_output,
                                               SampleOutput val_output);

  virtual bool uses_request_row_draft_kv() const { return false; }
  virtual bool prepare_context_kv_write(const TargetInput&,
                                        torch::Tensor&,
                                        torch::Tensor&,
                                        torch::Tensor&) const {
    return true;
  }

  virtual bool prepare_draft_padding_tokens(LlmForwardInput& query_input);
  virtual torch::Tensor build_draft_logits_indices(int32_t num_requests) const;

  LlmForwardInput make_draft_query_input(const TargetInput& input) const;
  void prepare_query_inputs(LlmForwardInput& query_input);
  void prepare_validate_inputs(const TargetInput& input,
                               TargetInput& validate_input);

 private:
  torch::Tensor draft_positions_host(const TargetInput& input) const;

  bool prepare_draft_metadata(LlmForwardInput& query_input);

  void write_context_kv(const TargetInput& input,
                        const torch::Tensor& context_hidden,
                        const torch::Tensor& positions_device,
                        const torch::Tensor& new_cache_slots_device);

 protected:
  torch::Tensor anchor_token_ids(const TargetInput& input) const;

  int64_t expected_context_hidden_size_ = 0;
  // Whether the target model owns recurrent (linear attention) layers.
  bool target_is_hybrid_recurrent_ = false;

 private:
  CachedDeviceIndices draft_logits_indices_;
};

}  // namespace xllm
