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

#include "core/distributed_runtime/kv_cache_allocation_codec.h"

#include <google/protobuf/util/message_differencer.h>

#include <limits>
#include <utility>

namespace xllm {

void KVCacheAllocationCodec::encode_layout(
    const ModelCacheLayout& layout,
    proto::KVCacheAllocation* allocation) const {
  allocation->set_version(kVersion);
  allocation->set_block_size(layout.block_size());
  allocation->set_kv_split_size(layout.kv_split_size());
  allocation->set_layerwise_split_size(layout.layerwise_split_size());
  allocation->set_use_npu_nz_layout(layout.use_npu_nz_layout());
  allocation->set_grouped_kv_reuse(layout.grouped_kv_reuse());
  allocation->mutable_layers()->Reserve(
      static_cast<int32_t>(layout.num_layers()));
  for (int32_t id = 0; id < layout.num_layers(); ++id) {
    const auto& layer = layout.layer(id);
    auto* binding = allocation->add_layers();
    if (layer.kv_source) {
      binding->set_kv_source(*layer.kv_source);
    }
    if (layer.topk_source) {
      binding->set_topk_source(*layer.topk_source);
    }
    if (layer.owner_rank) {
      binding->set_owner_rank(*layer.owner_rank);
    }
    binding->set_reindex(layer.reindex);
    binding->set_history_ratio(layer.history_ratio);
  }

  for (const auto& row : layout.allocation_rows()) {
    // Shape-only placeholders, e.g. K/V for all-linear models, own no bytes.
    if (row.layers().empty()) {
      continue;
    }
    auto* storage = allocation->add_storage();
    storage->set_pool(static_cast<proto::BlockType>(row.pool()));
    storage->set_role(row.role().to_string());
    storage->mutable_owner_layers()->Assign(row.layers().begin(),
                                            row.layers().end());
    storage->mutable_shape()->Assign(row.shape().begin(), row.shape().end());
    storage->set_dtype(torch::toString(row.dtype()));
    storage->set_rows_per_unit(row.rows_per_unit());
    storage->set_packing(
        static_cast<proto::KVCacheAllocation::Storage::Packing>(row.packing()));
    for (const auto& view : row.views()) {
      auto* slice = storage->add_views();
      slice->set_role(view.role.to_string());
      slice->set_offset(view.offset);
      slice->set_width(view.width);
    }
  }
}

Status KVCacheAllocationCodec::encode(
    const KVCacheAllocation& allocation,
    proto::AllocateKVCacheRequest* request) const {
  const auto& [shape, layout, draft] = allocation;
  if (draft && (!layout || !draft->layout || draft->draft)) {
    return {StatusCode::INVALID_ARGUMENT,
            "Expected one target and one draft layout"};
  }
  if (!shape.has_key_cache_shape() || shape.key_cache_shape().empty()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing KV cache shape"};
  }
  if (layout && !shape.matches_layout(*layout)) {
    return {StatusCode::INVALID_ARGUMENT,
            "KV cache shape disagrees with the planned allocation"};
  }
  request->Clear();
  shape.to_proto(request->mutable_kv_cache_shape());
  if (layout) {
    encode_layout(*layout, request->mutable_allocation());
  }
  if (draft) {
    return encode(*draft, request->mutable_draft());
  }
  return {};
}

Status KVCacheAllocationCodec::decode(
    const proto::AllocateKVCacheRequest& request,
    KVCacheShape* shape) const {
  if (request.has_draft() &&
      (!request.has_allocation() || !request.draft().has_allocation() ||
       request.draft().has_draft())) {
    return {StatusCode::INVALID_ARGUMENT,
            "Expected one target and one draft layout"};
  }
  const auto& wire = request.kv_cache_shape();
  if (wire.key_cache_shape().empty()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing KV cache shape"};
  }
  if (request.has_allocation()) {
    if (request.allocation().version() != kVersion) {
      return {StatusCode::INVALID_ARGUMENT,
              "Missing or unsupported KV cache allocation version"};
    }
    // A versioned layout must account for every shape field on the wire.
    if (!wire.GetReflection()->GetUnknownFields(wire).empty()) {
      return {StatusCode::INVALID_ARGUMENT, "Unknown KV cache shape fields"};
    }
  }
  // The shape adapter reads the state length and checkpoint stride before
  // computing storage. Reject malformed dimensions before indexing them.
  if ((wire.conv_cache_shape_size() != 0 || wire.ssm_cache_shape_size() != 0) &&
      (wire.conv_cache_shape_size() != 3 || wire.ssm_cache_shape_size() != 4 ||
       wire.conv_cache_shape(0) <= 0 || wire.ssm_cache_shape(0) <= 0 ||
       wire.conv_cache_shape(1) < 0 || wire.conv_cache_shape(2) < 0 ||
       wire.ssm_cache_shape(0) % wire.conv_cache_shape(0) != 0 ||
       wire.ssm_cache_shape(0) / wire.conv_cache_shape(0) >
           std::numeric_limits<int32_t>::max())) {
    return {StatusCode::INVALID_ARGUMENT,
            "Invalid recurrent KV cache dimensions"};
  }
  if (wire.kpool_tail_shape_size() == 4 &&
      (wire.kpool_tail_shape(2) < 0 ||
       wire.kpool_tail_shape(2) > std::numeric_limits<int32_t>::max())) {
    return {StatusCode::INVALID_ARGUMENT, "Invalid KPool tail length"};
  }
  auto decoded = KVCacheShape::try_from_proto(wire);
  if (!decoded) {
    return {StatusCode::INVALID_ARGUMENT, "Invalid KV cache shape"};
  }
  *shape = std::move(*decoded);
  return {};
}

Status KVCacheAllocationCodec::validate(
    const proto::KVCacheAllocation& allocation,
    const ModelCacheLayout& layout) const {
  proto::KVCacheAllocation expected;
  encode_layout(layout, &expected);
  // Exact equality includes optional field presence, ordered owners and views.
  // Never compute tensor strides from untrusted row dimensions.
  if (!google::protobuf::util::MessageDifferencer::Equals(allocation,
                                                          expected)) {
    return {StatusCode::INVALID_ARGUMENT,
            "KV cache allocation does not match worker layout"};
  }
  return {};
}

}  // namespace xllm
