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

#include <algorithm>
#include <limits>
#include <utility>

namespace xllm {
namespace {

using google::protobuf::util::MessageDifferencer;

void encode_layout(const ModelCacheLayout& layout,
                   proto::KVCacheAllocation* allocation) {
  allocation->set_version(kKVCacheAllocationVersion);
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

// Rebind only the unit counts. The worker must see the same physical shapes
// through field 1 that the planner selected for the versioned allocation.
bool matches_shape(const proto::KVCacheShape& shape,
                   const ModelCacheLayout& layout) {
  if (layout.is_grouped() != shape.grouped_cache_layout() ||
      layout.num_layers() == 0) {
    return false;
  }
  KVCacheCapacity capacity;
  capacity.shared_slab_count(shape.shared_slab_count())
      .shared_draft_layers(shape.shared_draft_layers());
  if (layout.is_grouped()) {
    if (shape.key_cache_shape_size() != 3 ||
        std::any_of(shape.key_cache_shape().begin(),
                    shape.key_cache_shape().end(),
                    [](int64_t count) { return count < 0; })) {
      return false;
    }
    capacity.swa_count(shape.key_cache_shape(0));
    if (layout.grouped_kv_reuse()) {
      capacity.c1_count(shape.key_cache_shape(1))
          .c2_count(shape.key_cache_shape(2));
    } else {
      capacity.c4_count(shape.key_cache_shape(1))
          .c128_count(shape.key_cache_shape(2));
    }
  } else {
    capacity.n_blocks(shape.key_cache_shape(0));
  }
  if (shape.conv_cache_shape_size() > 0) {
    capacity.num_linear_state_blocks(shape.conv_cache_shape(0));
  } else if (shape.kpool_tail_shape_size() > 0) {
    capacity.num_linear_state_blocks(shape.kpool_tail_shape(0));
  }
  for (const auto& row : layout.allocation_rows()) {
    const int64_t units = row.pool() == BlockType::LINEAR
                              ? capacity.num_linear_state_blocks()
                              : capacity.n_blocks();
    if (units < 0 || row.rows_per_unit() <= 0 ||
        (row.role() == KVCacheTensorRole::KPOOL_TAIL && units == 0) ||
        units > std::numeric_limits<int64_t>::max() / row.rows_per_unit()) {
      return false;
    }
  }
  KVCacheShape bound(capacity, layout);
  bound.set_shared_fabric_host_storage(shape.shared_fabric_host_storage());
  proto::KVCacheShape expected;
  bound.to_proto(&expected);
  return MessageDifferencer::Equals(shape, expected);
}

}  // namespace

Status encode_kv_cache_request(const KVCacheShape& shape,
                               const ModelCacheLayout* layout,
                               std::optional<uint32_t> worker_version,
                               proto::AllocateKVCacheRequest* request) {
  if (!shape.has_key_cache_shape() || shape.key_cache_shape().empty()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing KV cache shape"};
  }
  if (layout && worker_version != kKVCacheAllocationVersion) {
    return {StatusCode::INVALID_ARGUMENT,
            "Worker does not support KV cache allocation v1"};
  }
  proto::AllocateKVCacheRequest encoded;
  shape.to_proto(encoded.mutable_kv_cache_shape());
  if (layout) {
    if (!matches_shape(encoded.kv_cache_shape(), *layout)) {
      return {StatusCode::INVALID_ARGUMENT,
              "KV cache shape disagrees with the planned allocation"};
    }
    encode_layout(*layout, encoded.mutable_allocation());
  }
  *request = std::move(encoded);
  return {};
}

Status decode_kv_cache_request(
    const proto::AllocateKVCacheRequest& request,
    const std::function<std::optional<ModelCacheLayout>(const KVCacheShape&)>&
        resolve_layout,
    KVCacheShape* shape) {
  const auto& wire = request.kv_cache_shape();
  if (wire.key_cache_shape().empty()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing KV cache shape"};
  }
  const auto& allocation = request.allocation();
  if (request.has_allocation() &&
      allocation.version() != kKVCacheAllocationVersion) {
    return {StatusCode::INVALID_ARGUMENT,
            "Missing or unsupported KV cache allocation version"};
  }
  // The shape adapter reads the state length and checkpoint stride before
  // computing storage. Reject malformed dimensions before indexing them.
  if ((wire.conv_cache_shape_size() != 0 || wire.ssm_cache_shape_size() != 0) &&
      (wire.conv_cache_shape_size() != 3 || wire.ssm_cache_shape_size() != 4 ||
       wire.conv_cache_shape(0) <= 0 || wire.ssm_cache_shape(0) <= 0 ||
       wire.conv_cache_shape(1) < 0 || wire.conv_cache_shape(2) < 0 ||
       wire.ssm_cache_shape(0) % wire.conv_cache_shape(0) != 0)) {
    return {StatusCode::INVALID_ARGUMENT,
            "Invalid recurrent KV cache dimensions"};
  }
  auto decoded = KVCacheShape::try_from_proto(wire);
  if (!decoded) {
    return {StatusCode::INVALID_ARGUMENT, "Invalid KV cache shape"};
  }
  if (!request.has_allocation()) {
    *shape = std::move(*decoded);
    return {};
  }
  const auto layout = resolve_layout(*decoded);
  if (!layout) {
    return {StatusCode::INVALID_ARGUMENT,
            "Worker cannot support the requested KV cache layout"};
  }
  proto::KVCacheAllocation expected;
  encode_layout(*layout, &expected);
  // Exact equality includes optional field presence, ordered owners and views.
  // Never construct tensors or compute strides from untrusted row dimensions.
  if (!MessageDifferencer::Equals(allocation, expected)) {
    return {StatusCode::INVALID_ARGUMENT,
            "KV cache allocation does not match worker layout"};
  }
  if (!matches_shape(wire, *layout)) {
    return {StatusCode::INVALID_ARGUMENT,
            "KV cache shape disagrees with the worker allocation"};
  }
  *shape = std::move(*decoded);
  return {};
}

}  // namespace xllm
