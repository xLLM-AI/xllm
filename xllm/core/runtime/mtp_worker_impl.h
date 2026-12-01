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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/framework/speculative/embedding_cache.h"
#include "core/util/tensor_helper.h"
#include "runtime/draft_model_spec_worker_impl.h"

namespace xllm {

// MTP (Multi-Token Prediction) speculative worker.
// Uses a draft model to generate proposals, then validates with target model.
// Eagle3WorkerImpl inherits from this class.
class MTPWorkerImpl : public DraftModelSpecWorkerImpl {
 public:
  MTPWorkerImpl(const ParallelArgs& parallel_args,
                const torch::Device& device,
                const runtime::Options& options,
                WorkerType worker_type);

  ~MTPWorkerImpl() override;

 protected:
  static runtime::Options draft_options(const runtime::Options& options);

  MTPWorkerImpl(const ParallelArgs& parallel_args,
                const torch::Device& device,
                const runtime::Options& options,
                const runtime::Options& draft_options,
                WorkerType worker_type);

 public:
  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 private:
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_decode(const ForwardInput& inputs) override;
  std::optional<ForwardOutput> step_empty(const ForwardInput& inputs) override;

  struct ForwardInputs {
    ForwardInput target_forward_input;
    std::vector<ForwardInput> draft_forward_inputs;
  };

  void finalize_forward(ForwardOutput& output, ForwardInputs&& forward_inputs);

  virtual void check_draft_input_embedding(const torch::Tensor& embedding,
                                           std::string_view phase) const;

  virtual int64_t get_embedding_placeholder_size() const;
  KVCacheShape draft_kv_cache_shape(
      const KVCacheShape& target_kv_cache_shape) const override;

  std::optional<int64_t> decode_graph_block_table_capacity(
      const ForwardInput& input) const;
  EmbeddingCache::Retention embedding_retention() const override;
  ForwardInput prepare_decode_inputs(
      const ForwardInput& input,
      std::optional<int64_t> graph_block_table_capacity);
  void prepare_decode_graph_tasks_before_final_draft(const ForwardInput& input);

  ForwardInput prepare_draft_inputs(const ForwardInput& input,
                                    int32_t draft_idx);

  ForwardInput prepare_draft_extend_inputs(
      const ForwardInput& base_input,
      const std::vector<EmbeddingCache::DecodeState>& last_states,
      bool advance_step = false);

  torch::Tensor acquire_accepted_tokens_host_buffer(
      const torch::Tensor& accepted_tokens);
  bool device_target_context_ready_for_batch(const ForwardInput& input) const;

  std::vector<torch::Tensor> accepted_tokens_host_pool_;
  std::vector<int32_t> device_context_ready_embedding_ids_;
  std::vector<std::string> device_context_ready_request_ids_;
  torch::Tensor accepted_tokens_host_buffer_;
  // Model-managed KV layouts do not publish a primary block table. Expanded
  // verification still needs a zero-filled host control table, so retain one
  // pinned allocation and expose a row view for each batch.
  torch::Tensor decode_control_block_table_buffer_;

  struct DraftPrefixContext {
    std::string request_id;
    torch::Tensor tokens;
    torch::Tensor hidden;
    torch::Tensor base_position;
    torch::Tensor base_kv_seq_len;
    // Host-only capacity bound for all S verifier rows, independent of how
    // many tokens were accepted. Device lengths remain exact and separate.
    int32_t host_kv_upper_bound = 0;
  };
  // Own the complete verifier prefix across Host cache flushes and scheduler
  // reorder/retire transitions. A reused embedding slot must match request_id.
  std::unordered_map<int32_t, DraftPrefixContext> draft_prefix_contexts_;

  bool supports_combined_first_draft_ = false;
  bool use_verified_draft_prefix_ = false;
  bool full_target_replay_ = false;
  const int32_t pd_draft_position_offset_;

  CachedDeviceIndices logits_indices_;

#if defined(USE_NPU)
  // Stable-address sources consumed by the target ACL graph's leading input
  // update. The existing H2D preparation overlaps with the final draft, so no
  // extra graph-external D2D launch is introduced.
  torch::Tensor decode_graph_attention_host_buffer_;
  torch::Tensor decode_graph_attention_device_buffer_;
  torch::Tensor graph_token_ids_;
  std::shared_ptr<int> decode_graph_attention_buffer_owner_ =
      std::make_shared<int>(0);

  // Stable validate-sampling controls for the common single-sequence greedy
  // path.  Their values depend on speculative width, not tensor-parallel
  // topology, and are rebuilt only when that width changes.
  CachedDeviceIndices mtp_validate_greedy_indices_;
#endif

  struct PendingTargetContext {
    std::vector<int32_t> embedding_ids_;
    std::vector<std::string> request_ids_;
    torch::Tensor tokens_;
    torch::Tensor hidden_;
    torch::Tensor positions_;
    torch::Tensor kv_seq_lens_;
    torch::Tensor accepted_tokens_host_;
    std::vector<size_t> failed_sequence_indices_;
    StreamEventPtr ready_event_;
  };

  void prepare_draft_from_pending_target(ForwardInput& draft_input,
                                         const ModelParams& input_params,
                                         int32_t draft_position_offset = 0);
  ForwardInput prepare_draft_prefix(
      const ForwardInput& input,
      const std::vector<EmbeddingCache::DecodeState>& bootstrap_states);

  struct PendingDraftContext {
    std::vector<int32_t> dp_global_token_nums;
    std::vector<int32_t> raw_dp_global_token_nums;
    ForwardOutput output;
    ForwardInput prepared_input;
  };

  bool can_prelaunch_next_first_draft(const ForwardInput& input) const;
  void submit_pending_first_draft(const ParallelInput& target_parallel,
                                  const ForwardInput& draft_input);
  bool reuse_prelaunched_first_draft(const ForwardInput& input);

  std::optional<ForwardOutput> run_validate(
      const ForwardInput& input,
      const std::vector<ForwardOutput>& draft_outputs,
      ForwardInput&& target_decode_input,
      ForwardInputs&& forward_inputs);
  void flush_pending_target_context();

  std::optional<PendingTargetContext> pending_target_context_;
  std::optional<PendingDraftContext> pending_draft_context_;

  struct EagleDraftBatch {
    EagleDraftInput draft_input_;
    MtpTopkStatePtr mtp_topk_state_;
  };

  struct CachedEagleDraftInput {
    std::string request_id_;
    size_t batch_index_;
    std::shared_ptr<const EagleDraftBatch> batch_;
  };

  void cache_eagle_draft_input(const EmbeddingInput& embedding,
                               EagleDraftInput draft_input,
                               MtpTopkStatePtr mtp_topk_state);
  ForwardOutput take_eagle_draft_output(const EmbeddingInput& embedding,
                                        bool keep_logits);

  std::unordered_map<int32_t, CachedEagleDraftInput> eagle_draft_inputs_;
  torch::Tensor embedding_placeholder_;
};
}  // namespace xllm
