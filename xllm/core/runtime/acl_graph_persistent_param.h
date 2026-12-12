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

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/model/model_params.h"
#include "core/kernels/npu/paged_attention_plan.h"
#include "core/runtime/options.h"

namespace xllm::npu {

int64_t decode_block_table_capacity(int64_t max_position_embeddings,
                                    int64_t block_size);

int32_t get_mla_capture_kv_seq_len_bucket(const ModelParams& params,
                                          const runtime::Options& options);

// Helper class to hold persistent parameters for graph execution
// Multiple AclGraph instances can share the same GraphPersistentParam object
class GraphPersistentParam final {
 public:
  GraphPersistentParam(const ModelArgs& args,
                       const torch::Device& device,
                       const runtime::Options& options,
                       bool is_hybrid_linear_attention = false,
                       bool supports_mla_graph_kv_bucketing = false);

  ~GraphPersistentParam();

  // Update persistent tensors with new input data
  // If return_capture_params is true, returns persistent graph inputs.
  // buffer references. During capture, pass for_capture=true so model-specific
  // host parameters can be bucketed for graph tiling/workspace. During replay,
  // return_capture_params may still be true for metadata refresh, but
  // for_capture must stay false so dynamic host metadata uses actual lengths.
  // update_paged_attention_plan can be disabled when FIA graph tasks replace
  // the paged-attention task for the current graph.
  std::optional<ModelParams> update(const torch::Tensor& tokens,
                                    const torch::Tensor& k_cache,
                                    const torch::Tensor& v_cache,
                                    const torch::Tensor& positions,
                                    const ModelParams& params,
                                    uint32_t padded_num_tokens,
                                    bool return_capture_params = false,
                                    bool skip_token_update = false,
                                    bool for_capture = false,
                                    bool update_paged_attention_plan = true);

  void update_tokens(const torch::Tensor& tokens,
                     const ModelParams& params,
                     uint32_t padded_num_tokens);

  void update_bound_decode_inputs(const torch::Tensor& positions,
                                  const ModelParams& params);

  // Getter methods for persistent tensors
  torch::Tensor persistent_tokens(uint32_t actual_tokens = 0) const {
    if (actual_tokens > 0) {
      return persistent_tokens_.slice(
          /*dim=*/0, /*start=*/0, /*end=*/actual_tokens);
    }
    return persistent_tokens_;
  }
  torch::Tensor persistent_positions(uint32_t actual_tokens = 0) const {
    if (actual_tokens > 0) {
      return persistent_positions_.slice(
          /*dim=*/0, /*start=*/0, /*end=*/actual_tokens);
    }
    return persistent_positions_;
  }
  const runtime::Options& options() const;
  bool uses_fia_decode(const ModelParams& params) const;
  std::shared_ptr<kernel::npu::PagedAttentionTiling>
  clone_paged_attention_tiling() const;
  std::optional<kernel::npu::PagedAttentionPlanDescriptor>
  classify_paged_decode_plan(const torch::Tensor& k_cache,
                             const torch::Tensor& v_cache,
                             const ModelParams& params);
  torch::Tensor hidden_states(uint32_t actual_tokens = 0) const {
    if (actual_tokens > 0) {
      return hidden_states_.slice(
          /*dim=*/0, /*start=*/0, /*end=*/actual_tokens);
    }
    return hidden_states_;
  }
  void set_hidden_states(const torch::Tensor& value) {
    const uint32_t result_tokens = value.size(0);
    hidden_states_.slice(/*dim=*/0, /*start=*/0, /*end=*/result_tokens)
        .copy_(value, /*non_blocking=*/true);
  }
  torch::Tensor aux_hidden_states(uint32_t actual_tokens = 0) const {
    if (!aux_hidden_states_.defined() || aux_hidden_states_.numel() == 0) {
      return aux_hidden_states_;
    }
    if (actual_tokens > 0) {
      return aux_hidden_states_.slice(
          /*dim=*/0, /*start=*/0, /*end=*/actual_tokens);
    }
    return aux_hidden_states_;
  }
  void set_aux_hidden_states(const torch::Tensor& value);

 private:
  int64_t update_eplb_decode_token_mask(const ModelParams& input_params,
                                        uint32_t padded_num_tokens);

  const ModelArgs& args_;
  const torch::Device& device_;
  const runtime::Options& options_;
  const int32_t num_decode_tokens_per_req_;
  const int64_t max_graph_tokens_;

  // Persistent tensors
  torch::Tensor persistent_tokens_;
  torch::Tensor persistent_positions_;
  torch::Tensor persistent_new_cache_slots_;
  torch::Tensor persistent_eplb_decode_token_mask_;
  torch::Tensor persistent_block_tables_;
  torch::Tensor persistent_new_cache_slots_default_;
  torch::Tensor persistent_block_tables_default_;
  torch::Tensor hidden_states_;

  torch::Tensor q_seq_lens_;
  torch::Tensor kv_seq_lens_;
  torch::Tensor seq_lens_default_;
  std::vector<int32_t> persistent_host_q_seq_lens_;
  std::vector<int32_t> persistent_host_kv_seq_lens_;
  std::vector<int32_t> capture_host_q_seq_lens_;
  std::vector<int32_t> capture_host_kv_seq_lens_;

  // for deepseekv3.2
  torch::Tensor q_cu_seq_lens_;

  // for mtp model
  torch::Tensor persistent_embedding_;
  torch::Tensor persistent_linear_state_indices_;
  torch::Tensor persistent_linear_state_read_indices_;
  torch::Tensor persistent_num_accepted_tokens_;

  // ModelOutput fields
  torch::Tensor aux_hidden_states_;

  std::mutex paged_attention_plan_mutex_;
  std::unique_ptr<kernel::npu::PagedAttentionPlan> paged_attention_plan_;

  // Flag indicating whether the model uses hybrid linear attention
  // (e.g., Qwen3.5/Next with gated delta net layers)
  const bool supports_fia_decode_;
  // Flag indicating whether MLA graph capture uses KV length bucketing.
  bool supports_mla_graph_kv_bucketing_;

  // Persistent dp/cp ep padding buffers. Pre-allocated in constructor with
  // max decode capacity so that graph capture and replay always reference
  // stable device addresses, regardless of actual vs bucket token counts.
  DpEpPaddingData persistent_dp_ep_padding_;

  // Persistent int8 mega_moe active-token mask. Pre-allocated with max
  // decode graph token capacity; capture records its address so replays can
  // mark real rows via the mask without recapturing the graph.
  torch::Tensor persistent_mega_active_mask_;

  // Copy src padding data into pre-allocated persistent buffers.
  void update_persistent_dp_ep_padding(const DpEpPaddingData& src,
                                       uint32_t padded_tokens,
                                       int32_t dp_layout_size);
  void replace_capture_dp_ep_padding(const DpEpPaddingData& src,
                                     uint32_t padded_tokens,
                                     int32_t dp_layout_size,
                                     DpEpPaddingData& dst) const;
};

}  // namespace xllm::npu
