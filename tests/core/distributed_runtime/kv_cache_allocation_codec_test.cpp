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

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "core/framework/parallel_state/parallel_args.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_cache_layout_creator.h"

namespace xllm {
namespace {

class KVCacheAllocationCodecTest : public ::testing::Test {
 protected:
  void SetUp() override {
    args_.n_layers(2).n_heads(4).n_kv_heads(2).head_dim(16);
    options_.block_size = 16;
    options_.layerwise_split_size = 2;
    capacity_.n_blocks(8);
  }

  void encode() {
    auto layout = std::make_shared<ModelCacheLayout>(args_, options_);
    const KVCacheShape shape(capacity_, *layout);
    proto::AllocateKVCacheRequest request;
    const Status status = codec_.encode({shape, layout}, &request);
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(request_.ParseFromString(request.SerializeAsString()));
  }

  std::shared_ptr<const ModelCacheLayout> worker_layout() const {
    runtime::Options worker;
    worker.block_size(static_cast<int32_t>(options_.block_size))
        .kv_cache_dtype(options_.kv_cache_dtype);
    ParallelArgs parallel(
        /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
    parallel.layerwise_split_size(options_.layerwise_split_size)
        .kv_split_size(options_.kv_split_size);
    return try_create_worker_cache_layout(
        args_,
        worker,
        parallel,
        decoded_,
        options_.dtype,
        request_.allocation().use_npu_nz_layout());
  }

  KVCacheAllocationCodec codec_;
  ModelArgs args_;
  CacheLayoutOptions options_;
  KVCacheCapacity capacity_;
  proto::AllocateKVCacheRequest request_;
  KVCacheShape decoded_;
};

TEST_F(KVCacheAllocationCodecTest, RejectsPartialAndNestedDraftAllocations) {
  ASSERT_NO_FATAL_FAILURE(encode());
  auto* draft = request_.mutable_draft();
  *draft->mutable_kv_cache_shape() = request_.kv_cache_shape();
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
  *draft->mutable_allocation() = request_.allocation();
  EXPECT_TRUE(codec_.decode(request_, &decoded_).ok());
  draft->mutable_draft();
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
  draft->clear_draft();
  request_.clear_allocation();
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
}

TEST_F(KVCacheAllocationCodecTest, ReadsLegacyShape) {
  const ModelCacheLayout layout(args_, options_);
  const KVCacheShape shape(capacity_, layout);
  proto::AllocateKVCacheRequest legacy;
  shape.to_proto(legacy.mutable_kv_cache_shape());
  ASSERT_TRUE(request_.ParseFromString(legacy.SerializeAsString()));
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  EXPECT_EQ(decoded_.key_cache_shape(), shape.key_cache_shape());
}

TEST_F(KVCacheAllocationCodecTest, RejectsMissingAndUnknownVersions) {
  ASSERT_NO_FATAL_FAILURE(encode());
  auto* allocation = request_.mutable_allocation();
  allocation->clear_version();
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
  for (const uint32_t version : {0u, 2u}) {
    allocation->set_version(version);
    EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
  }
  EXPECT_FALSE(decoded_.has_key_cache_shape());
}

TEST_F(KVCacheAllocationCodecTest, DistinguishesZeroFromMissingRankAndPool) {
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  auto* allocation = request_.mutable_allocation();
  ASSERT_EQ(allocation->layers_size(), 2);
  ASSERT_EQ(allocation->storage_size(), 2);
  EXPECT_EQ(allocation->layers(0).owner_rank(), 0);
  allocation->mutable_layers(0)->clear_owner_rank();
  EXPECT_FALSE(codec_.validate(*allocation, *layout).ok());
  allocation->mutable_layers(0)->set_owner_rank(0);
  ASSERT_TRUE(codec_.validate(*allocation, *layout).ok());
  allocation->mutable_storage(0)->clear_pool();
  EXPECT_FALSE(codec_.validate(*allocation, *layout).ok());
  allocation->mutable_storage(0)->set_pool(proto::KV);
  allocation->mutable_storage(0)->clear_owner_layers();
  EXPECT_FALSE(codec_.validate(*allocation, *layout).ok());
}

TEST_F(KVCacheAllocationCodecTest,
       RejectsSameShapeWithDifferentDtypeOrPacking) {
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  options_.dtype = torch::kFloat16;
  const auto incompatible = worker_layout();
  ASSERT_TRUE(incompatible);
  EXPECT_TRUE(decoded_.matches_layout(*incompatible));
  EXPECT_FALSE(codec_.validate(request_.allocation(), *incompatible).ok());
  options_.dtype = torch::kBFloat16;
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  ASSERT_TRUE(codec_.validate(request_.allocation(), *layout).ok());
  auto* row = request_.mutable_allocation()->mutable_storage(0);
  row->set_packing(proto::KVCacheAllocation::Storage::NZ);
  EXPECT_FALSE(codec_.validate(request_.allocation(), *layout).ok());
}

TEST_F(KVCacheAllocationCodecTest,
       RejectsInconsistentIndexRowsWithSharedSlabs) {
  args_.index_n_heads(1).index_head_dim(8);
  options_.kv_split_size = 2;
  capacity_.shared_slab_count(7).shared_draft_layers(2);
  ASSERT_NO_FATAL_FAILURE(encode());
  auto* shape = request_.mutable_kv_cache_shape();
  shape->set_shared_fabric_host_storage(true);
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  ASSERT_TRUE(decoded_.matches_layout(*layout));
  ASSERT_TRUE(codec_.validate(request_.allocation(), *layout).ok());
  ASSERT_GT(shape->index_cache_shape_size(), 0);
  shape->set_index_cache_shape(0, shape->index_cache_shape(0) + 1);
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  EXPECT_FALSE(decoded_.matches_layout(*layout));
  proto::AllocateKVCacheRequest encoded;
  EXPECT_FALSE(codec_.encode({decoded_, layout}, &encoded).ok());
  EXPECT_FALSE(encoded.has_kv_cache_shape());
}

TEST_F(KVCacheAllocationCodecTest,
       ChecksUnknownShapeFieldsOnlyForVersionedRequests) {
  ASSERT_NO_FATAL_FAILURE(encode());
  auto* shape = request_.mutable_kv_cache_shape();
  shape->GetReflection()->MutableUnknownFields(shape)->AddVarint(
      /*number=*/1000, /*value=*/1);
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
  request_.clear_allocation();
  EXPECT_TRUE(codec_.decode(request_, &decoded_).ok());
}

TEST_F(KVCacheAllocationCodecTest, ChecksGroupedHistoryOwnersAndSources) {
  args_.model_type("deepseek_v41")
      .n_layers(3)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 1, 2})
      .kv_source_layer_ids({0, 2})
      .index_source_layer_ids({0, 1, 2});
  options_.block_size = 128;
  options_.layerwise_split_size = 1;
  capacity_.swa_count(8).c1_count(4).c2_count(2);
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  EXPECT_TRUE(decoded_.has_grouped_cache_layout());
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  EXPECT_TRUE(decoded_.matches_layout(*layout));
  EXPECT_TRUE(codec_.validate(request_.allocation(), *layout).ok());
  auto* allocation = request_.mutable_allocation();
  ASSERT_EQ(allocation->layers_size(), 3);
  EXPECT_TRUE(allocation->layers(1).reindex());
  EXPECT_EQ(allocation->layers(1).kv_source(), 0);
  allocation->mutable_layers(1)->clear_kv_source();
  EXPECT_FALSE(codec_.validate(*allocation, *layout).ok());
  request_.mutable_kv_cache_shape()->add_value_cache_shape(1);
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  EXPECT_FALSE(decoded_.matches_layout(*layout));
}

TEST_F(KVCacheAllocationCodecTest,
       RejectsInvalidRecurrentDimensionsBeforeBinding) {
  args_.linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(8)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3)
      .layer_types({"linear_attention", "full_attention"});
  options_.linear_ssm_checkpoint_stride = 2;
  capacity_.num_linear_state_blocks(3);
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  EXPECT_EQ(decoded_.linear_ssm_checkpoint_stride(), 2);
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  EXPECT_TRUE(decoded_.matches_layout(*layout));
  EXPECT_TRUE(codec_.validate(request_.allocation(), *layout).ok());
  auto* shape = request_.mutable_kv_cache_shape();
  shape->set_ssm_cache_shape(0, 5);
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
  shape->set_ssm_cache_shape(0, 6);
  shape->set_conv_cache_shape(1, -1);
  EXPECT_FALSE(codec_.decode(request_, &decoded_).ok());
}

TEST_F(KVCacheAllocationCodecTest, RejectsIncompatibleCompressedKPoolWorker) {
  args_.model_type("glm5_next")
      .index_n_heads(1)
      .index_head_dim(16)
      .index_kpool(4)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true);
  options_.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  capacity_.num_linear_state_blocks(3);
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  EXPECT_TRUE(decoded_.matches_layout(*layout));
  EXPECT_TRUE(codec_.validate(request_.allocation(), *layout).ok());
  options_.dtype = torch::kFloat16;
  EXPECT_FALSE(worker_layout());
  options_.dtype = torch::kBFloat16;
  options_.block_size = 15;
  EXPECT_FALSE(worker_layout());
}

#if defined(USE_NPU)
TEST_F(KVCacheAllocationCodecTest, PreservesPackedMlaViewAtZeroOffset) {
  args_.model_type("glm_moe_dsa")
      .enable_mla(true)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .head_dim(576);
  options_.kv_cache_dtype = "int8";
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(codec_.decode(request_, &decoded_).ok());
  const auto layout = worker_layout();
  ASSERT_TRUE(layout);
  EXPECT_TRUE(decoded_.matches_layout(*layout));
  EXPECT_TRUE(codec_.validate(request_.allocation(), *layout).ok());
  auto* row = request_.mutable_allocation()->mutable_storage(0);
  ASSERT_EQ(row->views_size(), 1);
  EXPECT_EQ(row->views(0).role(), "value");
  EXPECT_EQ(row->views(0).offset(), 0);
  row->mutable_views(0)->clear_offset();
  EXPECT_FALSE(codec_.validate(request_.allocation(), *layout).ok());
}
#endif

}  // namespace
}  // namespace xllm
