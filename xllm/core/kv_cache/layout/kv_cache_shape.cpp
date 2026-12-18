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
#include <utility>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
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
  options.enable_prefix_cache =
      KVCacheConfig::get_instance().enable_prefix_cache();
  return options;
}

std::vector<int64_t> bind_shape(int64_t count,
                                const std::vector<int64_t>& unit_shape) {
  std::vector<int64_t> shape;
  shape.reserve(unit_shape.size() + 1);
  shape.emplace_back(count);
  shape.insert(shape.end(), unit_shape.begin(), unit_shape.end());
  return shape;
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

void pad_kv_cache_for_flashinfer(const runtime::Options& options,
                                 ModelCacheLayout& layout) {
  if (Platform::is_cuda() &&
      ModelConfig::is_python_model_impl(options.model_impl())) {
    layout.pad_full_kv_heads_for_flashinfer();
  }
}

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
  key_cache_shape_ = bind_shape(capacity.n_blocks(), layout.key_block_shape());
  if (layout.value_block_shape()) {
    value_cache_shape_ =
        bind_shape(capacity.n_blocks(), *layout.value_block_shape());
  }
  const int64_t index_blocks =
      capacity.n_blocks() * layout.index_block_multiplier();
  if (layout.index_block_shape()) {
    index_cache_shape_ = bind_shape(index_blocks, *layout.index_block_shape());
  }
  if (layout.index_scale_block_shape()) {
    index_cache_scale_shape_ =
        bind_shape(index_blocks, *layout.index_scale_block_shape());
  }
  if (layout.kpool_tail_state_shape()) {
    CHECK_GT(capacity.num_linear_state_blocks(), 0);
    kpool_tail_shape_ = bind_shape(capacity.num_linear_state_blocks(),
                                   *layout.kpool_tail_state_shape());
  }
  if (layout.conv_state_shape()) {
    conv_cache_shape_ = bind_shape(capacity.num_linear_state_blocks(),
                                   *layout.conv_state_shape());
    ssm_cache_shape_ = bind_shape(capacity.num_linear_state_blocks() *
                                      layout.linear_ssm_checkpoint_stride(),
                                  *layout.ssm_state_shape());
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
  KVCacheShape kv_cache_shape;
  kv_cache_shape.shared_fabric_host_storage_ =
      proto_shape.shared_fabric_host_storage();
  CHECK_GE(proto_shape.shared_slab_count(), 0);
  kv_cache_shape.shared_slab_count_ = proto_shape.shared_slab_count();
  CHECK_GE(proto_shape.shared_draft_layers(), 0);
  kv_cache_shape.shared_draft_layers_ = proto_shape.shared_draft_layers();
  CHECK(proto_shape.kpool_layout() ==
            static_cast<int32_t>(KPoolCacheLayout::PACKED) ||
        proto_shape.kpool_layout() ==
            static_cast<int32_t>(KPoolCacheLayout::COMPRESSED_WITH_TAIL))
      << "unknown kpool_layout=" << proto_shape.kpool_layout();
  kv_cache_shape.kpool_layout_ =
      static_cast<KPoolCacheLayout>(proto_shape.kpool_layout());
  if (proto_shape.kpool_tail_shape_size() > 0) {
    CHECK_EQ(proto_shape.kpool_tail_shape_size(), 4);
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
    const runtime::Options& draft_options,
    int64_t draft_world_size) {
  CHECK(!target_kv_cache_shape.key_cache_shape().empty())
      << "target KV cache shape must contain key cache shape";
  if (target_kv_cache_shape.has_grouped_cache_layout()) {
    return target_kv_cache_shape;
  }

  const bool has_linear_capacity = draft_capacity.num_linear_state_blocks() > 0;
  draft_capacity
      .shared_draft_layers(target_kv_cache_shape.shared_draft_layers())
      .n_blocks(target_kv_cache_shape.key_cache_shape()[0])
      .block_size(draft_options.block_size())
      .kpool_layout(target_kv_cache_shape.kpool_layout());
  if (target_kv_cache_shape.has_kpool_tail_shape()) {
    draft_capacity
        .num_linear_state_blocks(target_kv_cache_shape.kpool_tail_shape()[0])
        .kpool_tail_len(target_kv_cache_shape.kpool_tail_shape()[2]);
  }
  CacheLayoutOptions options = storage_layout_options(
      draft_capacity, draft_model_args, draft_world_size);
  options.kv_cache_dtype = draft_options.kv_cache_dtype();
  options.mla_packed_c8.reset();
  auto layout = ModelCacheLayout::for_storage(draft_model_args, options);
  pad_kv_cache_for_flashinfer(draft_options, layout);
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
