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

class DFlashWorkerImpl : public DraftModelSpecWorkerImpl {
 public:
  DFlashWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options,
                   WorkerType worker_type = WorkerType::LLM);

  ~DFlashWorkerImpl() override;

  void drain_pending_execution() override;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 protected:
  struct PendingTargetContext {
    std::vector<int32_t> embedding_ids;
    std::vector<std::string> request_ids;
    torch::Tensor accepted_tokens_host;
    StreamEventPtr ready_event;
  };

  struct PendingDraftContext {
    std::vector<uint64_t> dp_generations;
    std::vector<int32_t> embedding_ids;
    std::vector<std::string> request_ids;
    ForwardOutput output;
    ForwardInput prepared_input;
    torch::Tensor anchors;
    bool is_empty_rank = false;
  };

  struct StepRetainedInputs {
    ForwardInput draft_forward_input;
    ForwardInput target_forward_input;
    ForwardInput validate_input;
    torch::Tensor context_hidden;
    torch::Tensor committed_slots;
  };

  virtual bool supports_decode_draft_prelaunch() const { return false; }
  bool needs_compute_stream_wait_before_prepare() const override {
    return !(supports_decode_draft_prelaunch() && enable_schedule_overlap() &&
             is_draft_prelaunch_enabled());
  }

  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;

  virtual std::optional<ForwardOutput> run_draft_and_verify(
      const ForwardInput& input);

  virtual std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const ForwardInput& input,
      ForwardInput& validate_input,
      ForwardInput& draft_forward_input);

  ForwardOutput run_target_forward(const torch::Tensor& draft_token_ids,
                                   ForwardInput& validate_input,
                                   ForwardInput& target_forward_input,
                                   bool prepare_on_compute_stream = false);
  std::optional<ForwardOutput> finalize_verify(const ForwardInput& input,
                                               ForwardOutput target_output,
                                               SampleOutput val_output);
  std::optional<ForwardOutput> finalize_verify_with_prelaunch(
      const ForwardInput& input,
      ForwardInput validate_input,
      ForwardInput draft_forward_input,
      ForwardInput target_forward_input,
      ForwardOutput target_output,
      SampleOutput val_output);
  void commit_accepted_tokens(const ForwardInput& input,
                              const torch::Tensor& embeddings,
                              torch::Tensor& accepted_tokens);
  std::optional<ForwardOutput> finish_verify(const ForwardInput& input,
                                             ForwardOutput target_output,
                                             SampleOutput val_output);

  void flush_pending_target_context();
  void drain_and_discard_pending_draft();
  bool pending_draft_matches(const ForwardInput& input,
                             bool is_empty_rank) const;
  bool can_commit_context_kv_on_device(
      const ForwardInput& input,
      const ForwardInput& validate_input,
      const torch::Tensor& accepted_tokens) const;
  bool can_prelaunch_next_decode_draft(
      const ForwardInput& input,
      const ForwardInput* validate_input = nullptr) const;
  ForwardInput prepare_prelaunch_query_input(
      const ForwardInput& input,
      const ForwardInput& validate_input,
      const torch::Tensor& accepted_tokens,
      torch::Tensor& next_anchors);

  ForwardInput make_draft_query_input(const ForwardInput& input) const;
  void prepare_query_inputs(ForwardInput& query_input);
  void prepare_validate_inputs(const ForwardInput& input,
                               ForwardInput& validate_input);

  void write_context_kv(const ForwardInput& input,
                        const torch::Tensor& context_hidden,
                        const torch::Tensor& positions_device,
                        const torch::Tensor& new_cache_slots_device,
                        bool wait_for_write = true);

  torch::Tensor anchor_token_ids(const ForwardInput& input) const;

  int64_t expected_context_hidden_size_ = 0;
  // Whether the target model owns recurrent (linear attention) layers.
  bool target_is_hybrid_recurrent_ = false;
  std::optional<PendingTargetContext> pending_target_context_;
  std::optional<PendingDraftContext> pending_draft_context_;
  std::shared_ptr<StepRetainedInputs> current_step_retained_;
  std::shared_ptr<StepRetainedInputs> previous_step_retained_;

 private:
  torch::Tensor draft_positions_host(const ForwardInput& input) const;
  bool prepare_draft_metadata(ForwardInput& query_input);
  CachedDeviceIndices draft_logits_indices_;
};

}  // namespace xllm
