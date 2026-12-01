/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <memory>
#include <type_traits>
#include <utility>

#include "core/framework/model/llm_model_params.h"
#include "core/framework/model/vlm_model_params.h"
namespace xllm {
class EmbeddingInputView final {
 public:
  explicit EmbeddingInputView(ModelEmbeddingInput& embedding)
      : input_embedding(embedding.input_embedding),
        embedding_ids(embedding.embedding_ids),
        linear_state_ids(embedding.linear_state_ids),
        linear_state_indices(embedding.linear_state_indices),
        linear_state_read_ids(embedding.linear_state_read_ids),
        linear_state_read_indices(embedding.linear_state_read_indices),
        request_ids(embedding.request_ids),
        extra_token_ids(embedding.extra_token_ids) {}
  torch::Tensor& input_embedding;
  std::vector<int32_t>& embedding_ids;
  std::vector<int32_t>& linear_state_ids;
  torch::Tensor& linear_state_indices;
  std::vector<int32_t>& linear_state_read_ids;
  torch::Tensor& linear_state_read_indices;
  std::vector<std::string>& request_ids;
  std::vector<int32_t>& extra_token_ids;
};

class GraphInputView final {
 public:
  template <typename Graph>
  explicit GraphInputView(Graph& graph)
      : attn_mask(graph.attn_mask),
        tiling_data(graph.tiling_data),
        expanded_kv_seq_lens(graph.expanded_kv_seq_lens),
        expanded_block_tables(graph.expanded_block_tables),
        expanded_paged_kv_indptr(graph.expanded_paged_kv_indptr),
        expanded_paged_kv_indices(graph.expanded_paged_kv_indices),
        expanded_paged_kv_last_page_len(graph.expanded_paged_kv_last_page_len),
        expanded_tiling_data(graph.expanded_tiling_data),
        expanded_kv_seq_lens_vec(graph.expanded_kv_seq_lens_vec),
        input_tokens_override(graph.input_tokens_override)
#if defined(USE_DCU)
        ,
        use_dense_flash_attention(graph.use_dense_flash_attention)
#endif
#if defined(USE_NPU)
        ,
        acl_graph_task_update_context(graph.acl_graph_task_update_context)
#endif
  {
  }
  torch::Tensor& attn_mask;
  torch::Tensor& tiling_data;
  torch::Tensor& expanded_kv_seq_lens;
  torch::Tensor& expanded_block_tables;
  torch::Tensor& expanded_paged_kv_indptr;
  torch::Tensor& expanded_paged_kv_indices;
  torch::Tensor& expanded_paged_kv_last_page_len;
  torch::Tensor& expanded_tiling_data;
  std::vector<int32_t>& expanded_kv_seq_lens_vec;
  torch::Tensor& input_tokens_override;

#if defined(USE_DCU)
  bool& use_dense_flash_attention;
#endif
#if defined(USE_NPU)
  std::shared_ptr<npu::AclGraphTaskUpdateContext>&
      acl_graph_task_update_context;
#endif
};

class ModelParamsView;
class ModelInputSnapshotOwner {
 public:
  virtual ~ModelInputSnapshotOwner() = default;
  virtual ModelParamsView view() = 0;
  virtual std::shared_ptr<ModelInputSnapshotOwner> to(
      const torch::Device& device) const = 0;
};
class ModelInputSnapshot final {
 public:
  ModelInputSnapshot() = default;
  template <typename NativeParams>
  explicit ModelInputSnapshot(NativeParams params);
  ModelInputSnapshot(const ModelInputSnapshot&) = delete;
  ModelInputSnapshot& operator=(const ModelInputSnapshot&) = delete;
  ModelInputSnapshot(ModelInputSnapshot&&) = default;
  ModelInputSnapshot& operator=(ModelInputSnapshot&&) = default;
  // A returned view retains this explicit native snapshot and can outlive
  // the snapshot handle, including when returned from a graph helper.
  ModelParamsView view() const;
  ModelInputSnapshot to(const torch::Device& device) const;

 private:
  friend class ModelParamsView;
  explicit ModelInputSnapshot(std::shared_ptr<ModelInputSnapshotOwner> owner)
      : owner_(std::move(owner)) {}
  std::shared_ptr<ModelInputSnapshotOwner> owner_;
};
// Shallow borrowed execution view: construction and copying never copy native
// host vectors or multimodal payloads.
class ModelParamsView final {
 private:
  enum class Domain { LLM, VLM };
  std::shared_ptr<ModelInputSnapshotOwner> snapshot_owner_;
  void* native_owner_ = nullptr;
  Domain domain_;
  VlmVisionInput* multimodal_ = nullptr;

 public:
  template <typename Owner>
    requires(std::is_same_v<Owner, LlmModelParams> ||
             std::is_same_v<Owner, VlmModelParams>)
  explicit ModelParamsView(Owner& owner)
      : native_owner_(&owner),
        domain_(std::is_same_v<Owner, LlmModelParams> ? Domain::LLM
                                                      : Domain::VLM),
        meta(owner.meta),
        attention(owner.attention),
        embedding(owner.embedding),
        parallel(owner.parallel),
        expert(owner.expert),
        graph(owner.graph),
        linear_state_validity_mask(owner.linear_state_validity_mask),
        multi_block_tables(owner.multi_block_tables),
        prefill_without_cache(owner.prefill_without_cache),
        num_accepted_tokens(owner.num_accepted_tokens),
        mtp_topk_state(owner.mtp_topk_state),
        num_accepted_tokens_host(owner.num_accepted_tokens_host),
        attn_metadata(owner.attn_metadata),
        enable_graph(owner.enable_graph) {
    if constexpr (std::is_same_v<Owner, VlmModelParams>) {
      multimodal_ = &owner.multimodal;
    }
  }
  ModelParamsView(const ModelParamsView&) = default;
  ModelParamsView(ModelParamsView&&) = default;
  ModelParamsView& operator=(const ModelParamsView&) = delete;
  ModelParamsView& operator=(ModelParamsView&&) = delete;
  ModelInputSnapshot clone() const;
  ModelInputSnapshot to(const torch::Device& device) const;
  bool has_multimodal() const { return multimodal_ != nullptr; }
  VlmVisionInput& multimodal() const {
    CHECK(multimodal_ != nullptr) << "vision input requires VLM parameters";
    return *multimodal_;
  }
  void clear_linear_attention_state() {
    embedding.linear_state_ids.clear();
    embedding.linear_state_indices = torch::Tensor();
    embedding.linear_state_read_ids.clear();
    embedding.linear_state_read_indices = torch::Tensor();
    linear_state_validity_mask.clear();
  }

  bool record_layer(uint32_t layer_idx, const torch::Device& device) const {
#if defined(USE_MLU) || defined(USE_DCU)
    if (parallel.layer_synchronizer != nullptr) {
      return parallel.layer_synchronizer->record_current(layer_idx,
                                                         device.index());
    }
#else
    (void)layer_idx;
    (void)device;
#endif
    return true;
  }

  BatchInputMeta& meta;
  AttentionInputView attention;
  EmbeddingInputView embedding;
  ParallelInput& parallel;
  ExpertInput& expert;
  GraphInputView graph;
  std::vector<int64_t>& linear_state_validity_mask;
  std::vector<torch::Tensor>& multi_block_tables;
  bool& prefill_without_cache;
  torch::Tensor& num_accepted_tokens;
  MtpTopkStatePtr& mtp_topk_state;
  std::vector<int64_t>& num_accepted_tokens_host;
  std::shared_ptr<layer::AttentionMetadata>& attn_metadata;
  bool& enable_graph;

 private:
  friend class ModelInputSnapshot;
};
template <typename NativeParams>
class NativeModelInputSnapshotOwner final : public ModelInputSnapshotOwner {
 public:
  explicit NativeModelInputSnapshotOwner(NativeParams params)
      : params_(std::move(params)) {}
  ModelParamsView view() override { return ModelParamsView(params_); }
  std::shared_ptr<ModelInputSnapshotOwner> to(
      const torch::Device& device) const override {
    return std::make_shared<NativeModelInputSnapshotOwner>(params_.to(device));
  }

 private:
  NativeParams params_;
};
template <typename NativeParams>
ModelInputSnapshot::ModelInputSnapshot(NativeParams params)
    : owner_(std::make_shared<NativeModelInputSnapshotOwner<NativeParams>>(
          std::move(params))) {}
inline ModelParamsView ModelInputSnapshot::view() const {
  CHECK(owner_ != nullptr) << "cannot view an empty model input snapshot";
  ModelParamsView params = owner_->view();
  params.snapshot_owner_ = owner_;
  return params;
}
inline ModelInputSnapshot ModelInputSnapshot::to(
    const torch::Device& device) const {
  CHECK(owner_ != nullptr);
  return ModelInputSnapshot(owner_->to(device));
}
inline ModelInputSnapshot ModelParamsView::to(
    const torch::Device& device) const {
  CHECK(native_owner_ != nullptr);
  if (snapshot_owner_ != nullptr) {
    return ModelInputSnapshot(snapshot_owner_->to(device));
  }
  switch (domain_) {
    case Domain::LLM:
      return ModelInputSnapshot(
          static_cast<LlmModelParams*>(native_owner_)->to(device));
    case Domain::VLM:
      return ModelInputSnapshot(
          static_cast<VlmModelParams*>(native_owner_)->to(device));
  }
  LOG(FATAL) << "unknown model input domain";
  return ModelInputSnapshot();
}
inline ModelInputSnapshot ModelParamsView::clone() const {
  switch (domain_) {
    case Domain::LLM:
      return ModelInputSnapshot(
          static_cast<LlmModelParams*>(native_owner_)->clone());
    case Domain::VLM:
      return ModelInputSnapshot(
          static_cast<VlmModelParams*>(native_owner_)->clone());
  }
  LOG(FATAL) << "unknown model input domain";
  return ModelInputSnapshot();
}
}  // namespace xllm
