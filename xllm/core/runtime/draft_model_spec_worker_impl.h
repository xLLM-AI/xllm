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
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "core/framework/config/speculative_config.h"
#include "core/framework/speculative/draft_vocab_mapping.h"
#include "core/framework/speculative/embedding_cache.h"
#include "runtime/speculative_worker_impl.h"

namespace xllm {

class AttentionDeviceInput;
class LLMWorkerImpl;
class ForwardInput;

// Base for draft-model speculative workers (MTP, DFlash/DSpark); Suffix has no
// draft model and derives from SpeculativeWorkerImpl directly.
class DraftModelSpecWorkerImpl : public SpeculativeWorkerImpl {
 public:
  ~DraftModelSpecWorkerImpl() override;

  void drain_pending_execution() override;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

  bool has_draft_cache() const override { return true; }
  std::shared_ptr<const ModelCacheLayout> resolve_cache_layout(
      const KVCacheShape& shape,
      std::optional<bool> use_npu_nz_layout,
      CacheNamespace cache_namespace) const override;

  bool allocate_kv_cache(const KVCacheAllocation& allocation) override;

  std::optional<ForwardOutput> step(const ForwardInput& input) override;

#if defined(USE_NPU) || defined(USE_MLU)
  bool allocate_kv_cache_with_transfer(
      const KVCacheAllocation& allocation) override;
#endif

 protected:
  // Derived step_* paths build their own draft inputs.
  bool prepare_model_decode_continuation(
      ForwardInput& inputs,
      const ForwardOutput& prior_output) override;

  DraftModelSpecWorkerImpl(const ParallelArgs& parallel_args,
                           const torch::Device& device,
                           const runtime::Options& options,
                           WorkerType worker_type,
                           ParallelArgs draft_parallel_args,
                           const runtime::Options& draft_opts);

  // Only shape-only peers omit the draft allocation.
  virtual KVCacheShape draft_kv_cache_shape(
      const KVCacheShape& target_kv_cache_shape) const;

  std::tuple<int64_t, int64_t> estimate_kv_cache_capacity() override;

  void prepare_hierarchy_kv_transfers();
  void finalize_hierarchy_kv_transfers();

  ForwardOutput run_target_prefill(
      const ForwardInput& input,
      ForwardInput& processed_input,
      ForwardCompletion completion = ForwardCompletion::CALLER_RETAINS_INPUT);

  Slice<int64_t> prepare_target_prefill_output(ForwardOutput& output);

  void validate_decode_input(const ForwardInput& input) const;

  void update_decode_step_input(
      ForwardInput& input,
      const std::vector<EmbeddingCache::DecodeState>& last_states) const;

  // Caller holds the compute stream after waiting for the validate metadata.
  void prepare_verify_token_ids(ForwardInput& validate_input,
                                const torch::Tensor& draft_token_ids);

  std::optional<ForwardOutput> run_draft_forward(
      const ForwardInput& input,
      ForwardInput& draft_forward_input,
      Stream* prepare_stream = nullptr);

  ForwardOutput run_target_forward(const ForwardInput& validate_input,
                                   ForwardInput& target_forward_input,
                                   Stream* prepare_stream = nullptr);

  void broadcast_spec_tokens(torch::Tensor& tokens) const;
  void maybe_broadcast_spec_tokens(torch::Tensor& tokens,
                                   SamplingMode sampling_mode) const;

  torch::Tensor acquire_accepted_tokens_host_buffer(
      const torch::Tensor& accepted_tokens);

  static void set_decode_cache_slots(AttentionDeviceInput& attention,
                                     const torch::Tensor& cache_positions,
                                     int32_t block_size);

  bool is_draft_prelaunch_enabled() const;
  bool is_continuous_draft_prelaunch_enabled() const;
  static bool has_active_dp_tokens(const ForwardInput& input);
  static bool all_dp_ranks_pure_decode(const ForwardInput& input);
  static bool dp_json_allows_draft_prelaunch(const ForwardInput& input);
  static bool dp_max_kv_within_position_limit(const ForwardInput& input,
                                              int32_t max_position,
                                              int32_t margin);
  static bool dp_batch_generations_match(
      const std::vector<uint64_t>& expected_generations,
      const ForwardInput& input);
  static bool dp_kv_block_headroom_sufficient(const ForwardInput& input,
                                              int32_t required_tokens);

  std::unique_ptr<LLMWorkerImpl> draft_impl_;

#if defined(USE_NPU)
  void prepare_draft_padding(ModelParams& params,
                             bool acquire_graph_capture_lock);
  DpEpPaddingCache dp_ep_padding_cache_{2};
#endif
  std::unique_ptr<EmbeddingCache> embedding_cache_;

  DraftVocabMapping draft_vocab_;
  std::vector<torch::Tensor> accepted_tokens_host_pool_;
  torch::Tensor accepted_tokens_host_buffer_;

 private:
  void allocate_draft_kv_cache(const KVCacheAllocation& allocation,
                               const std::shared_ptr<KVTransfer>& transfer);
  void prepare_shared_pd_kv_transfer();
  void finish_kv_cache_allocation(int64_t blocks);
  bool allocate_pools(const KVCacheAllocation& allocation, bool with_transfer);
  bool use_orthogonal_cp_consensus() const;
};

}  // namespace xllm
