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

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/framework/model/model_input_types.h"

namespace xllm::layer {
struct AttentionMetadata;
struct ExpandedDecodeMetadata;
}  // namespace xllm::layer

namespace xllm {

class ModelParamsView;

void register_attention_metadata_views(pybind11::module_& module);

class PyExpandedDecodeMetadataView final {
 public:
  explicit PyExpandedDecodeMetadataView(
      std::shared_ptr<layer::AttentionMetadata> metadata);

  bool enabled() const;
  pybind11::object kv_seq_lens() const;
  pybind11::object block_table() const;
  pybind11::object paged_kv_indptr() const;
  pybind11::object paged_kv_indices() const;
  pybind11::object paged_kv_last_page_len() const;
  pybind11::object paged_attention_tiling_data() const;
  pybind11::object kv_seq_lens_host() const;
  const std::vector<int32_t>& kv_seq_lens_host_values() const;

 private:
  const layer::ExpandedDecodeMetadata& metadata() const;

  std::shared_ptr<layer::AttentionMetadata> metadata_;
};

class PyAttentionMetadataView final {
 public:
  PyAttentionMetadataView(std::shared_ptr<layer::AttentionMetadata> metadata,
                          const ModelParamsView& params,
                          bool is_draft_engine);

  const torch::Tensor& slot_mapping() const;
  pybind11::object local_slot_mapping() const;
  int32_t kv_split_size() const;
  int32_t kv_split_rank() const;
  bool has_kv_shard() const;
  const torch::Tensor& paged_kv_indptr() const;
  const torch::Tensor& paged_kv_indices() const;
  const torch::Tensor& paged_kv_last_page_len() const;
  pybind11::object qo_indptr() const;
  pybind11::object q_cu_seq_lens() const;
  const std::vector<int64_t>& q_cu_seq_lens_host_values() const;
  pybind11::object kv_cu_seq_lens() const;
  pybind11::object kv_seq_lens_host() const;
  const std::vector<int32_t>& kv_seq_lens_host_values() const;
  const std::vector<int32_t>& new_cache_slots_host_values() const;
  pybind11::object q_seq_lens_host() const;
  pybind11::list multi_block_tables() const;
  pybind11::tuple swa_prefix_replay() const;
  const std::vector<int32_t>& decoder_replay_starts() const;
  const std::vector<int32_t>& decoder_replay_dp_token_counts() const;
  pybind11::object block_table() const;
  pybind11::object shared_full_block_table() const;
  pybind11::object shared_full_slot_mapping() const;
  int32_t shared_full_read_padding_page() const;
  pybind11::object kv_seq_lens() const;
  pybind11::object linear_state_indices() const;
  pybind11::object linear_state_read_indices() const;
  pybind11::object linear_state_write_indices() const;
  pybind11::object num_accepted_tokens() const;
  const std::vector<int64_t>& num_accepted_tokens_host_values() const;
  const std::vector<int32_t>& kpool_query_lens() const;
  pybind11::object has_initial_state() const;
  const std::vector<int32_t>& dp_execution_token_counts() const;
  const std::vector<int32_t>& raw_dp_execution_token_counts() const;
  const std::vector<int32_t>& dp_global_sequence_nums() const;
  const std::vector<int32_t>& dp_global_kv_max_seq_lens() const;
  const std::vector<int32_t>& dp_is_decode() const;
  pybind11::object q_seq_lens() const;
  PyExpandedDecodeMetadataView expanded_decode_metadata() const;
  int64_t max_query_len() const;
  int64_t max_seq_len() const;
  pybind11::object prepared_attention_state() const;
  void set_prepared_attention_state(pybind11::object value);
  pybind11::object dsa_metadata() const;
  void set_dsa_metadata(pybind11::object value);
  pybind11::object dsa_positions() const;
  void set_dsa_positions(pybind11::object value);
  pybind11::object dsa_cos_sin() const;
  void set_dsa_cos_sin(pybind11::object value);
  pybind11::object dsa_c4_cos_sin() const;
  void set_dsa_c4_cos_sin(pybind11::object value);
  pybind11::object dsa_c128_cos_sin() const;
  void set_dsa_c128_cos_sin(pybind11::object value);
  int64_t dsa_graph_block_table_cols() const;
  void set_dsa_graph_block_table_cols(int64_t value);
  bool dsa_graph_mode() const;
  void set_dsa_graph_mode(bool value);
  bool decode_kv_per_request() const { return decode_kv_per_request_; }
  bool is_prefill() const;
  bool is_chunked_prefill() const;
  bool is_mixed() const;
  // Present widths are positive; null means variable widths or absent layout.
  std::optional<int32_t> decode_query_width() const {
    return decode_query_width_;
  }
  int32_t num_speculative_tokens() const;
  bool is_target_verify() const { return is_target_verify_; }
  bool is_dummy() const;

 private:
  static torch::Tensor make_host_int32_view(
      const std::shared_ptr<layer::AttentionMetadata>& metadata,
      std::vector<int32_t>& host_vec);

  std::shared_ptr<layer::AttentionMetadata> metadata_;
  bool decode_kv_per_request_;
  bool is_chunked_prefill_ = false;
  bool is_target_verify_ = false;
  std::optional<int32_t> decode_query_width_;
  torch::Tensor kv_seq_lens_host_;
  torch::Tensor q_seq_lens_host_;
  std::vector<int32_t> new_cache_slots_host_values_;
  std::vector<torch::Tensor> multi_block_tables_;
  torch::Tensor shared_full_block_table_;
  torch::Tensor shared_full_slot_mapping_;
  int32_t shared_full_read_padding_page_ = 0;
  torch::Tensor linear_state_indices_;
  torch::Tensor linear_state_read_indices_;
  torch::Tensor num_accepted_tokens_;
  std::vector<int64_t> num_accepted_tokens_host_values_;
  std::vector<int32_t> dp_execution_token_counts_;
  std::vector<int32_t> raw_dp_execution_token_counts_;
  std::vector<int32_t> decoder_replay_dp_token_counts_;
  std::vector<int32_t> dp_global_sequence_nums_;
  std::vector<int32_t> dp_global_kv_max_seq_lens_;
  std::vector<int32_t> dp_is_decode_;
  SwaPrefixReplayInput swa_prefix_replay_;
  std::shared_ptr<void> prepared_attention_holder_;
  std::shared_ptr<void> dsa_metadata_holder_;
  torch::Tensor dsa_positions_;
  torch::Tensor dsa_cos_sin_;
  torch::Tensor dsa_c4_cos_sin_;
  torch::Tensor dsa_c128_cos_sin_;
  int64_t dsa_graph_block_table_cols_ = 0;
  bool dsa_graph_mode_ = false;
};

}  // namespace xllm
