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

#include "core/kv_cache/layout/kv_cache_shape.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "worker.pb.h"

namespace xllm {

namespace {
CacheLayoutOptions storage_layout_options(const KVCacheCapacity& capacity,
                                          const ModelArgs& model_args,
                                          int64_t world_size) {
  CacheLayoutOptions options;
  options.world_size = world_size;
  options.block_size = capacity.block_size();
  options.kv_split_size = capacity.kv_split_size();
  options.kpool_layout = capacity.kpool_layout();
  options.mla_packed_c8 = capacity.enable_mla_kv_cache_quant();
  options.indexer_cache_dtype =
      capacity.enable_indexer_cache_quant() ? "int8" : "auto";
  options.linear_conv_state_len = capacity.linear_conv_state_len() > 0
                                      ? capacity.linear_conv_state_len()
                                      : model_args.linear_conv_kernel_dim() - 1;
  options.linear_ssm_checkpoint_stride =
      std::max<int64_t>(capacity.linear_ssm_checkpoint_stride(), 1);
  options.kpool_tail_len = capacity.kpool_tail_len();
  if (capacity.model_layout()) {
    options.use_npu_nz_layout = capacity.model_layout()->use_npu_nz_layout();
  }
  return options;
}

std::vector<int64_t> repeated_field_to_vector(
    const google::protobuf::RepeatedField<int64_t>& field) {
  return std::vector<int64_t>(field.begin(), field.end());
}

void add_shape_to_proto(const std::vector<int64_t>& shape,
                        google::protobuf::RepeatedField<int64_t>* proto_shape) {
  CHECK(proto_shape != nullptr) << "proto_shape must not be nullptr.";
  proto_shape->Reserve(static_cast<int32_t>(shape.size()));
  for (const int64_t dim : shape) {
    proto_shape->Add(dim);
  }
}

}  // namespace

KVCacheShape::KVCacheShape(const KVCacheCapacity& capacity,
                           const ModelArgs& model_args,
                           int64_t world_size)
    : KVCacheShape(
          capacity,
          ModelCacheLayout::for_storage(
              model_args,
              storage_layout_options(capacity, model_args, world_size))) {}

KVCacheShape::KVCacheShape(const KVCacheCapacity& capacity,
                           const ModelCacheLayout& layout)
    : shared_slab_count_(capacity.shared_slab_count()),
      shared_draft_layers_(capacity.shared_draft_layers()) {
  CHECK_GE(shared_slab_count_, 0);
  CHECK_GE(shared_draft_layers_, 0);
  if (layout.is_grouped()) {
    shape_kind_ = ShapeKind::GROUPED_POOL;
    key_cache_shape_ = std::vector<int64_t>{
        capacity.swa_count(),
        layout.grouped_kv_reuse() ? capacity.c1_count() : capacity.c4_count(),
        layout.grouped_kv_reuse() ? capacity.c2_count()
                                  : capacity.c128_count()};
    return;
  }
  kpool_layout_ = layout.storage_kpool_layout();
  using Role = KVCacheTensorRole;
  for (const auto& row : layout.allocation_rows()) {
    const int64_t units = row.pool() == BlockType::LINEAR
                              ? capacity.num_linear_state_blocks()
                              : capacity.n_blocks();
    switch (row.role()) {
      case Role::KEY:
        key_cache_shape_ = row.bind(units);
        for (const auto& view : row.views()) {
          if (view.role == Role::VALUE) {
            value_cache_shape_ = key_cache_shape_;
            value_cache_shape_->back() = view.width;
          }
        }
        break;
      case Role::VALUE:
        value_cache_shape_ = row.bind(units);
        break;
      case Role::INDEX:
        index_cache_shape_ = row.bind(units);
        break;
      case Role::INDEX_SCALE:
        index_cache_scale_shape_ = row.bind(units);
        break;
      case Role::KPOOL_TAIL:
        CHECK_GT(units, 0);
        kpool_tail_shape_ = row.bind(units);
        break;
      case Role::CONV:
        conv_cache_shape_ = row.bind(units);
        break;
      case Role::SSM:
        ssm_cache_shape_ = row.bind(units);
        break;
      default:
        // Separate K/V scales are implicit in the existing shape protocol.
        break;
    }
  }
}

const std::vector<int64_t>& KVCacheShape::key_cache_shape() const {
  CHECK(key_cache_shape_.has_value()) << "key_cache_shape is not initialized.";
  return *key_cache_shape_;
}

const std::vector<int64_t>& KVCacheShape::value_cache_shape() const {
  if (!value_cache_shape_.has_value()) {
    return empty_shape();
  }
  return *value_cache_shape_;
}

const std::vector<int64_t>& KVCacheShape::index_cache_shape() const {
  if (!index_cache_shape_.has_value()) {
    return empty_shape();
  }
  return *index_cache_shape_;
}

const std::vector<int64_t>& KVCacheShape::index_cache_scale_shape() const {
  if (!index_cache_scale_shape_.has_value()) {
    return empty_shape();
  }
  return *index_cache_scale_shape_;
}

const std::vector<int64_t>& KVCacheShape::kpool_tail_shape() const {
  return kpool_tail_shape_.has_value() ? *kpool_tail_shape_ : empty_shape();
}

bool KVCacheShape::has_kpool_tail_shape() const {
  return kpool_tail_shape_.has_value();
}

const std::vector<int64_t>& KVCacheShape::conv_cache_shape() const {
  if (!conv_cache_shape_.has_value()) {
    return empty_shape();
  }
  return *conv_cache_shape_;
}

const std::vector<int64_t>& KVCacheShape::ssm_cache_shape() const {
  if (!ssm_cache_shape_.has_value()) {
    return empty_shape();
  }
  return *ssm_cache_shape_;
}

bool KVCacheShape::has_key_cache_shape() const {
  return key_cache_shape_.has_value();
}

bool KVCacheShape::has_value_cache_shape() const {
  return value_cache_shape_.has_value();
}

bool KVCacheShape::has_index_cache_shape() const {
  return index_cache_shape_.has_value();
}

bool KVCacheShape::has_index_cache_scale_shape() const {
  return index_cache_scale_shape_.has_value();
}

bool KVCacheShape::has_conv_cache_shape() const {
  return conv_cache_shape_.has_value();
}

bool KVCacheShape::has_ssm_cache_shape() const {
  return ssm_cache_shape_.has_value();
}

int64_t KVCacheShape::linear_ssm_checkpoint_stride() const {
  if (!has_conv_cache_shape() || !has_ssm_cache_shape()) {
    return 1;
  }
  CHECK(!conv_cache_shape().empty() && !ssm_cache_shape().empty());
  const int64_t checkpoint_stride =
      linear_ssm_checkpoint_stride(conv_cache_shape()[0], ssm_cache_shape()[0]);
  CHECK_GT(checkpoint_stride, 0);
  return checkpoint_stride;
}

int64_t KVCacheShape::linear_ssm_checkpoint_stride(int64_t logical_slots,
                                                   int64_t physical_rows) {
  CHECK_GT(logical_slots, 0);
  CHECK_EQ(physical_rows % logical_slots, 0)
      << "SSM physical rows must be divisible by logical sequence slots.";
  return physical_rows / logical_slots;
}

bool KVCacheShape::matches_layout(const ModelCacheLayout& layout) const {
  if (!key_cache_shape_ || key_cache_shape_->empty() ||
      layout.is_grouped() != has_grouped_cache_layout() ||
      layout.num_layers() == 0) {
    return false;
  }

  // Recover logical counts only. Binding them through the layout preserves
  // physical row multipliers and packed views without inferring either here.
  KVCacheCapacity capacity;
  capacity.shared_slab_count(shared_slab_count_)
      .shared_draft_layers(shared_draft_layers_);
  const auto& key = *key_cache_shape_;
  if (layout.is_grouped()) {
    if (key.size() != 3 ||
        std::any_of(
            key.begin(), key.end(), [](int64_t count) { return count < 0; })) {
      return false;
    }
    capacity.swa_count(key[0]);
    if (layout.grouped_kv_reuse()) {
      capacity.c1_count(key[1]).c2_count(key[2]);
    } else {
      capacity.c4_count(key[1]).c128_count(key[2]);
    }
  } else {
    capacity.n_blocks(key.front());
    if (conv_cache_shape_) {
      capacity.num_linear_state_blocks(conv_cache_shape_->front());
    } else if (kpool_tail_shape_) {
      capacity.num_linear_state_blocks(kpool_tail_shape_->front());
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
  }

  KVCacheShape expected(capacity, layout);
  expected.set_shared_fabric_host_storage(shared_fabric_host_storage_);
  return *this == expected;
}

void KVCacheShape::print_shapes() const {
  if (shape_kind_ == ShapeKind::GROUPED_POOL) {
    LOG(INFO) << "Initializing grouped kv cache pools: [" << key_cache_shape()
              << "]";
    return;
  }

  if (has_key_cache_shape()) {
    LOG(INFO) << "Initializing k cache with shape: [" << key_cache_shape()
              << "]";
  }
  if (has_value_cache_shape()) {
    LOG(INFO) << "Initializing v cache with shape: [" << value_cache_shape()
              << "]";
  }
  if (has_index_cache_shape()) {
    LOG(INFO) << "Initializing indexer cache with shape: ["
              << index_cache_shape() << "]";
  }
  if (has_kpool_tail_shape()) {
    LOG(INFO) << "Initializing KPool tail with shape: [" << kpool_tail_shape()
              << "]";
  }
  if (has_index_cache_scale_shape()) {
    LOG(INFO) << "Initializing indexer cache scale with shape: ["
              << index_cache_scale_shape() << "]";
  }
  if (has_conv_cache_shape()) {
    LOG(INFO) << "Initializing conv cache with shape: [" << conv_cache_shape()
              << "]";
  }
  if (has_ssm_cache_shape()) {
    LOG(INFO) << "Initializing ssm cache with shape: [" << ssm_cache_shape()
              << "]";
  }
}

void KVCacheShape::to_proto(proto::KVCacheShape* proto_shape) const {
  CHECK(proto_shape != nullptr) << "proto_shape must not be nullptr.";
  proto_shape->Clear();
  proto_shape->set_shared_fabric_host_storage(shared_fabric_host_storage_);
  proto_shape->set_grouped_cache_layout(has_grouped_cache_layout());
  proto_shape->set_kpool_layout(static_cast<int32_t>(kpool_layout_));
  proto_shape->set_shared_slab_count(shared_slab_count_);
  proto_shape->set_shared_draft_layers(shared_draft_layers_);
  if (has_kpool_tail_shape()) {
    add_shape_to_proto(kpool_tail_shape(),
                       proto_shape->mutable_kpool_tail_shape());
  }
  add_shape_to_proto(key_cache_shape(), proto_shape->mutable_key_cache_shape());
  if (has_value_cache_shape()) {
    add_shape_to_proto(value_cache_shape(),
                       proto_shape->mutable_value_cache_shape());
  }
  if (has_index_cache_shape()) {
    add_shape_to_proto(index_cache_shape(),
                       proto_shape->mutable_index_cache_shape());
  }
  if (has_index_cache_scale_shape()) {
    add_shape_to_proto(index_cache_scale_shape(),
                       proto_shape->mutable_index_cache_scale_shape());
  }
  if (has_conv_cache_shape()) {
    add_shape_to_proto(conv_cache_shape(),
                       proto_shape->mutable_conv_cache_shape());
    add_shape_to_proto(ssm_cache_shape(),
                       proto_shape->mutable_ssm_cache_shape());
  }
}

KVCacheShape KVCacheShape::from_proto(const proto::KVCacheShape& proto_shape) {
  auto shape = try_from_proto(proto_shape);
  CHECK(shape.has_value()) << "Invalid KV cache shape";
  return std::move(*shape);
}

std::optional<KVCacheShape> KVCacheShape::try_from_proto(
    const proto::KVCacheShape& proto_shape) {
  if (proto_shape.shared_slab_count() < 0 ||
      proto_shape.shared_draft_layers() < 0 ||
      (proto_shape.kpool_layout() !=
           static_cast<int32_t>(KPoolCacheLayout::PACKED) &&
       proto_shape.kpool_layout() !=
           static_cast<int32_t>(KPoolCacheLayout::COMPRESSED_WITH_TAIL)) ||
      (proto_shape.kpool_tail_shape_size() != 0 &&
       proto_shape.kpool_tail_shape_size() != 4)) {
    return std::nullopt;
  }
  KVCacheShape kv_cache_shape;
  kv_cache_shape.shared_fabric_host_storage_ =
      proto_shape.shared_fabric_host_storage();
  kv_cache_shape.shared_slab_count_ = proto_shape.shared_slab_count();
  kv_cache_shape.shared_draft_layers_ = proto_shape.shared_draft_layers();
  kv_cache_shape.kpool_layout_ =
      static_cast<KPoolCacheLayout>(proto_shape.kpool_layout());
  if (proto_shape.kpool_tail_shape_size() > 0) {
    kv_cache_shape.kpool_tail_shape_ =
        repeated_field_to_vector(proto_shape.kpool_tail_shape());
  }
  if (proto_shape.grouped_cache_layout()) {
    kv_cache_shape.shape_kind_ = ShapeKind::GROUPED_POOL;
  }
  kv_cache_shape.key_cache_shape_ =
      repeated_field_to_vector(proto_shape.key_cache_shape());
  if (proto_shape.value_cache_shape_size() > 0) {
    kv_cache_shape.value_cache_shape_ =
        repeated_field_to_vector(proto_shape.value_cache_shape());
  }
  if (proto_shape.index_cache_shape_size() > 0) {
    kv_cache_shape.index_cache_shape_ =
        repeated_field_to_vector(proto_shape.index_cache_shape());
  }
  if (proto_shape.index_cache_scale_shape_size() > 0) {
    kv_cache_shape.index_cache_scale_shape_ =
        repeated_field_to_vector(proto_shape.index_cache_scale_shape());
  }
  if (proto_shape.conv_cache_shape_size() > 0) {
    kv_cache_shape.conv_cache_shape_ =
        repeated_field_to_vector(proto_shape.conv_cache_shape());
  }
  if (proto_shape.ssm_cache_shape_size() > 0) {
    kv_cache_shape.ssm_cache_shape_ =
        repeated_field_to_vector(proto_shape.ssm_cache_shape());
  }
  return kv_cache_shape;
}

const std::vector<int64_t>& KVCacheShape::empty_shape() {
  static const std::vector<int64_t> kEmptyShape;
  return kEmptyShape;
}

KVCacheShape build_speculative_draft_kv_cache_shape(
    const KVCacheShape& target_kv_cache_shape,
    KVCacheCapacity draft_capacity,
    const ModelArgs& draft_model_args,
    int64_t block_size,
    int64_t draft_world_size,
    const std::string& kv_cache_dtype,
    bool use_npu_nz_layout,
    bool pad_flashinfer_heads) {
  CHECK(!target_kv_cache_shape.key_cache_shape().empty())
      << "target KV cache shape must contain key cache shape";
  if (target_kv_cache_shape.has_grouped_cache_layout()) {
    return target_kv_cache_shape;
  }

  const bool has_linear_capacity = draft_capacity.num_linear_state_blocks() > 0;
  draft_capacity
      .shared_draft_layers(target_kv_cache_shape.shared_draft_layers())
      .n_blocks(target_kv_cache_shape.key_cache_shape()[0])
      .block_size(block_size)
      .kpool_layout(target_kv_cache_shape.kpool_layout());
  if (target_kv_cache_shape.has_kpool_tail_shape()) {
    draft_capacity
        .num_linear_state_blocks(target_kv_cache_shape.kpool_tail_shape()[0])
        .kpool_tail_len(target_kv_cache_shape.kpool_tail_shape()[2]);
  }
  CacheLayoutOptions options = storage_layout_options(
      draft_capacity, draft_model_args, draft_world_size);
  options.cache_namespace = CacheNamespace::SPEC_DRAFT;
  options.use_npu_nz_layout = use_npu_nz_layout;
  options.pad_flashinfer_heads_ = pad_flashinfer_heads;
  options.kv_cache_dtype = kv_cache_dtype;
  options.mla_packed_c8.reset();
  const ModelCacheLayout layout =
      ModelCacheLayout::for_storage(draft_model_args, options);
  CHECK(!layout.enable_linear_attention() || has_linear_capacity)
      << "Linear drafts require an explicit linear-state capacity.";
  CHECK(!layout.enable_kpool_cache() ||
        target_kv_cache_shape.kpool_layout() !=
            KPoolCacheLayout::COMPRESSED_WITH_TAIL ||
        target_kv_cache_shape.has_kpool_tail_shape())
      << "Compressed KPool drafts require a target KPool tail shape.";
  return KVCacheShape(draft_capacity, layout);
}

}  // namespace xllm
