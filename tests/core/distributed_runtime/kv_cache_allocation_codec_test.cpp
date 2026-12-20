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
    const ModelCacheLayout layout(args_, options_);
    const KVCacheShape shape(capacity_, layout);
    proto::AllocateKVCacheRequest request;
    const Status status = encode_kv_cache_request(
        shape, &layout, kKVCacheAllocationVersion, &request);
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(request_.ParseFromString(request.SerializeAsString()));
  }

  Status decode() {
    return decode_kv_cache_request(
        request_,
        [this](const KVCacheShape& shape) {
          ++resolutions_;
          runtime::Options worker;
          worker.block_size(static_cast<int32_t>(options_.block_size))
              .kv_cache_dtype(options_.kv_cache_dtype);
          ParallelArgs parallel(
              /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
          parallel.layerwise_split_size(options_.layerwise_split_size);
          return try_create_worker_cache_layout(
              args_, worker, parallel, shape, options_.dtype);
        },
        &decoded_);
  }

  ModelArgs args_;
  CacheLayoutOptions options_;
  KVCacheCapacity capacity_;
  proto::AllocateKVCacheRequest request_;
  KVCacheShape decoded_;
  int32_t resolutions_ = 0;
};

TEST_F(KVCacheAllocationCodecTest, ReadsLegacyShapeWithoutResolvingLayout) {
  const ModelCacheLayout layout(args_, options_);
  const KVCacheShape shape(capacity_, layout);
  proto::AllocateKVCacheRequest legacy;
  shape.to_proto(legacy.mutable_kv_cache_shape());
  ASSERT_TRUE(request_.ParseFromString(legacy.SerializeAsString()));
  ASSERT_TRUE(decode().ok());
  EXPECT_EQ(decoded_.key_cache_shape(), shape.key_cache_shape());
  EXPECT_EQ(resolutions_, 0);
}

TEST_F(KVCacheAllocationCodecTest,
       RejectsMissingAndUnknownVersionsBeforeResolution) {
  ASSERT_NO_FATAL_FAILURE(encode());
  auto* allocation = request_.mutable_allocation();
  allocation->clear_version();
  EXPECT_FALSE(decode().ok());
  for (const uint32_t version : {0u, 2u}) {
    allocation->set_version(version);
    EXPECT_FALSE(decode().ok());
  }
  EXPECT_EQ(resolutions_, 0);
  EXPECT_FALSE(decoded_.has_key_cache_shape());
}

TEST_F(KVCacheAllocationCodecTest, DistinguishesZeroFromMissingRankAndPool) {
  ASSERT_NO_FATAL_FAILURE(encode());
  ASSERT_TRUE(decode().ok());
  auto* allocation = request_.mutable_allocation();
  ASSERT_EQ(allocation->layers_size(), 2);
  ASSERT_EQ(allocation->storage_size(), 2);
  EXPECT_EQ(allocation->layers(0).owner_rank(), 0);
  allocation->mutable_layers(0)->clear_owner_rank();
  EXPECT_FALSE(decode().ok());
  allocation->mutable_layers(0)->set_owner_rank(0);
  ASSERT_TRUE(decode().ok());
  allocation->mutable_storage(0)->clear_pool();
  EXPECT_FALSE(decode().ok());
  allocation->mutable_storage(0)->set_pool(proto::KV);
  allocation->mutable_storage(0)->clear_owner_layers();
  EXPECT_FALSE(decode().ok());
}

TEST_F(KVCacheAllocationCodecTest,
       RejectsSameShapeWithDifferentDtypeOrPacking) {
  ASSERT_NO_FATAL_FAILURE(encode());
  options_.dtype = torch::kFloat16;
  EXPECT_FALSE(decode().ok());
  EXPECT_FALSE(decoded_.has_key_cache_shape());
  options_.dtype = torch::kBFloat16;
  ASSERT_TRUE(decode().ok());
  auto* row = request_.mutable_allocation()->mutable_storage(0);
  row->set_packing(proto::KVCacheAllocation::Storage::NZ);
  EXPECT_FALSE(decode().ok());
  row->set_packing(proto::KVCacheAllocation::Storage::PLAIN);
  request_.mutable_kv_cache_shape()->set_key_cache_shape(1, 99);
  EXPECT_FALSE(decode().ok());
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
  ASSERT_TRUE(decode().ok());
  EXPECT_TRUE(decoded_.has_grouped_cache_layout());
  auto* allocation = request_.mutable_allocation();
  ASSERT_EQ(allocation->layers_size(), 3);
  EXPECT_TRUE(allocation->layers(1).reindex());
  EXPECT_EQ(allocation->layers(1).kv_source(), 0);
  allocation->mutable_layers(1)->clear_kv_source();
  EXPECT_FALSE(decode().ok());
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
  ASSERT_TRUE(decode().ok());
  EXPECT_EQ(decoded_.linear_ssm_checkpoint_stride(), 2);
  auto* shape = request_.mutable_kv_cache_shape();
  shape->set_ssm_cache_shape(0, 5);
  EXPECT_FALSE(decode().ok());
  shape->set_ssm_cache_shape(0, 6);
  shape->set_conv_cache_shape(1, -1);
  EXPECT_FALSE(decode().ok());
  EXPECT_EQ(resolutions_, 1);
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
  ASSERT_TRUE(decode().ok());
  options_.dtype = torch::kFloat16;
  EXPECT_FALSE(decode().ok());
  options_.dtype = torch::kBFloat16;
  options_.block_size = 15;
  EXPECT_FALSE(decode().ok());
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
  ASSERT_TRUE(decode().ok());
  auto* row = request_.mutable_allocation()->mutable_storage(0);
  ASSERT_EQ(row->views_size(), 1);
  EXPECT_EQ(row->views(0).role(), "value");
  EXPECT_EQ(row->views(0).offset(), 0);
  row->mutable_views(0)->clear_offset();
  EXPECT_FALSE(decode().ok());
}
#endif

}  // namespace
}  // namespace xllm
