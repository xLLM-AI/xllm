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

#include "core/kv_cache/storage/cache_layout_builder.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/kv_cache/layout/flashinfer_cache_layout.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/kv_shard_layout.h"
#include "layers/common/kv_shard_batch_metadata.h"

namespace xllm {

namespace {

TEST(CacheLayoutBuilderTest, FlashinferResolvesPhysicalWidthWithoutModelType) {
  ModelArgs args;
  args.head_dim() = 96;
  configure_flashinfer_kv_cache_layout(args);
  EXPECT_EQ(args.head_dim(), 96);
  EXPECT_EQ(get_kv_cache_storage_head_dim(args), 128);
  configure_flashinfer_kv_cache_layout(args);
  EXPECT_EQ(get_kv_cache_storage_head_dim(args), 128);
}

TEST(CacheLayoutBuilderTest, FlashinferPreservesNativeAndMlaGeometry) {
  for (const int64_t head_dim : {64, 128, 256}) {
    ModelArgs args;
    args.head_dim() = head_dim;
    configure_flashinfer_kv_cache_layout(args);
    EXPECT_EQ(args.kv_cache_storage_head_dim(), 0);
    EXPECT_EQ(get_kv_cache_storage_head_dim(args), head_dim);
  }
  ModelArgs mla_args;
  mla_args.head_dim() = 96;
  mla_args.model_type(/*value=*/"deepseek_v2");
  configure_flashinfer_kv_cache_layout(mla_args);
  EXPECT_EQ(mla_args.kv_cache_storage_head_dim(), 0);
}

TEST(CacheLayoutBuilderTest, DescribesTokenMajorGqaHeads) {
  CacheTensorLayoutContext context;
  context.tp_rank = 1;
  context.tp_size = 3;
  context.block_token_capacity = 3;
  context.kv_head_count = 6;
  KVCacheTensor tensor{KVCacheTensorRole::KEY,
                       torch::zeros({2, 3, 2, 4}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::SHARDED);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::BLOCK);
  ASSERT_EQ(descriptor.spans.size(), 2U);
  EXPECT_EQ(descriptor.spans[0].logical_offset_bytes, 2U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[1].logical_offset_bytes, 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].logical_stride_bytes, 6U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].physical_stride_bytes, 2U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 1);
}

TEST(CacheLayoutBuilderTest, SelectsStableOwnerForMqaReplicas) {
  CacheTensorLayoutContext context;
  context.tp_rank = 3;
  context.tp_size = 4;
  context.block_token_capacity = 2;
  context.kv_head_count = 1;
  KVCacheTensor tensor{KVCacheTensorRole::VALUE,
                       torch::zeros({2, 2, 1, 8}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, SelectsContiguousReplicaGroupForGqaHeads) {
  CacheTensorLayoutContext context;
  context.tp_rank = 2;
  context.tp_size = 4;
  context.block_token_capacity = 2;
  context.kv_head_count = 2;
  KVCacheTensor tensor{KVCacheTensorRole::VALUE,
                       torch::zeros({2, 2, 1, 8}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].logical_offset_bytes, 8U * 4U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 2);
}

TEST(CacheLayoutBuilderTest, DescribesMlaAsWholeResourceReplica) {
  CacheTensorLayoutContext context;
  context.tp_rank = 2;
  context.tp_size = 4;
  context.enable_mla = true;
  KVCacheTensor tensor{KVCacheTensorRole::KEY,
                       torch::zeros({2, 3, 16}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region,
            static_cast<uint64_t>(tensor.tensor.nbytes() / 2));
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, DescribesSharedIndexerKeyAsReplica) {
  CacheTensorLayoutContext context;
  context.tp_rank = 7;
  context.tp_size = 8;
  context.block_token_capacity = 3;
  context.index_head_count = 64;
  KVCacheTensor tensor{KVCacheTensorRole::INDEX,
                       torch::zeros({2, 3, 1, 4}),
                       cache_group_id(BlockType::C4)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, DescribesSharedIndexerScaleAsReplica) {
  CacheTensorLayoutContext context;
  context.tp_rank = 3;
  context.tp_size = 4;
  context.block_token_capacity = 3;
  context.index_head_count = 64;
  KVCacheTensor tensor{KVCacheTensorRole::INDEX_SCALE,
                       torch::zeros({2, 3, 1}),
                       cache_group_id(BlockType::C4)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, DescribesSequenceScopedSsmHeads) {
  CacheTensorLayoutContext context;
  context.tp_rank = 1;
  context.tp_size = 2;
#if defined(USE_NPU)
  context.enable_mla = true;
#endif
  context.linear_value_head_count = 4;
  KVCacheTensor tensor{KVCacheTensorRole::SSM,
                       torch::zeros({2, 2, 3, 4}),
                       cache_group_id(BlockType::LINEAR),
                       /*sequence_scoped=*/true};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::SHARDED);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
  ASSERT_EQ(descriptor.spans.size(), 2U);
  EXPECT_EQ(descriptor.spans[0].logical_offset_bytes, 2U * 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 1U);
}

class LinearCacheLayoutTest : public ::testing::TestWithParam<bool> {};

TEST_P(LinearCacheLayoutTest, DescribesCheckpointedSsmRowsPerLogicalSlot) {
  CacheTensorLayoutContext context;
  context.enable_mla = GetParam();
  context.tp_rank = 1;
  context.tp_size = 2;
  context.linear_value_head_count = 4;
  context.linear_ssm_checkpoint_stride = 3;
  KVCacheTensor tensor{KVCacheTensorRole::SSM,
                       torch::zeros({6, 2, 3, 4}),
                       cache_group_id(BlockType::LINEAR),
                       /*sequence_scoped=*/true};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::SHARDED);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
  ASSERT_EQ(descriptor.spans.size(), 2U);
  for (size_t index = 0; index < descriptor.spans.size(); ++index) {
    const LogicalSpan& span = descriptor.spans[index];
    EXPECT_EQ(span.owner_tp_rank, 1);
    EXPECT_EQ(span.logical_offset_bytes, (2U + index) * 3U * 4U * 4U);
    EXPECT_EQ(span.physical_offset_bytes, index * 3U * 4U * 4U);
    EXPECT_EQ(span.bytes_per_region, 3U * 4U * 4U);
    EXPECT_EQ(span.repeat_count, 3U);
    EXPECT_EQ(span.logical_stride_bytes, 4U * 3U * 4U * 4U);
    EXPECT_EQ(span.physical_stride_bytes, 2U * 3U * 4U * 4U);
  }
}

TEST_P(LinearCacheLayoutTest, DescribesCompositeConvState) {
  CacheTensorLayoutContext context;
  context.enable_mla = GetParam();
  context.tp_rank = 1;
  context.tp_size = 2;
#if defined(USE_NPU)
  context.enable_mla = true;
#endif
  context.linear_key_head_count = 4;
  context.linear_value_head_count = 2;
  context.linear_key_head_dim = 3;
  context.linear_value_head_dim = 3;
  KVCacheTensor tensor{KVCacheTensorRole::CONV,
                       torch::zeros({2, 5, 15}),
                       cache_group_id(BlockType::LINEAR),
                       /*sequence_scoped=*/true};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::COMPOSITE);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
  ASSERT_EQ(descriptor.spans.size(), 5U);
  EXPECT_EQ(descriptor.spans[0].logical_tensor, "conv_key_a");
  EXPECT_EQ(descriptor.spans[2].logical_tensor, "conv_key_b");
  EXPECT_EQ(descriptor.spans[4].logical_tensor, "conv_value");
  const uint64_t logical_offsets[] = {24, 36, 24, 36, 12};
  for (size_t index = 0; index < descriptor.spans.size(); ++index) {
    const LogicalSpan& span = descriptor.spans[index];
    EXPECT_EQ(span.owner_tp_rank, 1);
    EXPECT_EQ(span.logical_offset_bytes, logical_offsets[index]);
    EXPECT_EQ(span.physical_offset_bytes, index * 3U * 4U);
    EXPECT_EQ(span.bytes_per_region, 3U * 4U);
    EXPECT_EQ(span.repeat_count, 5U);
    EXPECT_EQ(span.physical_stride_bytes, 15U * 4U);
  }
}

TEST_P(LinearCacheLayoutTest,
       DescribesAsymmetricConvHeadsAcrossTensorParallelRanks) {
  for (const int32_t rank : {0, 1}) {
    SCOPED_TRACE(rank);
    CacheTensorLayoutContext context;
    context.enable_mla = GetParam();
    context.tp_rank = rank;
    context.tp_size = 2;
    context.linear_key_head_count = 4;
    context.linear_value_head_count = 8;
    context.linear_key_head_dim = 64;
    context.linear_value_head_dim = 128;
    // Each shard packs Q[2,64], K[2,64] and V[4,128] per history row.
    KVCacheTensor tensor{
        KVCacheTensorRole::CONV,
        torch::zeros({2, 3, 768}, torch::dtype(torch::kBFloat16)),
        cache_group_id(BlockType::LINEAR),
        /*sequence_scoped=*/true};
    std::string error;
    ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
    ASSERT_TRUE(tensor.shard_descriptor.has_value());
    const auto& descriptor = *tensor.shard_descriptor;
    EXPECT_EQ(descriptor.kind, LogicalShardKind::COMPOSITE);
    EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
    ASSERT_EQ(descriptor.spans.size(), 8u);
    const uint64_t physical_offsets[] = {
        0, 128, 256, 384, 512, 768, 1024, 1280};
    for (size_t index = 0; index < descriptor.spans.size(); ++index) {
      const auto& span = descriptor.spans[index];
      const bool is_value = index >= 4;
      const size_t local_head = is_value ? index - 4 : index % 2;
      const uint64_t first_head =
          static_cast<uint64_t>(rank) * (is_value ? 4u : 2u);
      EXPECT_EQ(span.logical_tensor,
                index < 2   ? "conv_key_a"
                : index < 4 ? "conv_key_b"
                            : "conv_value");
      EXPECT_EQ(span.logical_offset_bytes,
                (first_head + local_head) * (is_value ? 256u : 128u));
      EXPECT_EQ(span.physical_offset_bytes, physical_offsets[index]);
      EXPECT_EQ(span.bytes_per_region, is_value ? 256u : 128u);
      EXPECT_EQ(span.logical_stride_bytes, is_value ? 2048u : 512u);
      EXPECT_EQ(span.physical_stride_bytes, 1536u);
      EXPECT_EQ(span.repeat_count, 3u);
      EXPECT_EQ(span.owner_tp_rank, rank);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(WithAndWithoutMla,
                         LinearCacheLayoutTest,
                         ::testing::Bool());

TEST(KVShardLayoutTest, MapsTokensAndSlots) {
  const int64_t dcp4_lengths[] = {128, 128, 1, 0};
  for (int32_t rank = 0; rank < 4; ++rank) {
    EXPECT_EQ(KVShardLayout(128, 4, rank).local_token_count(257),
              dcp4_lengths[rank]);
  }
  EXPECT_EQ(KVShardLayout(128, 2, 0).local_token_count(300), 172);
  EXPECT_EQ(KVShardLayout(128, 2, 1).local_token_count(300), 128);

  const torch::Tensor slots =
      torch::tensor({-1, 0, 127, 128, 255, 256}, torch::kInt32);
  EXPECT_TRUE(torch::equal(
      layer::localize_kv_shard_slots(slots, KVShardLayout(128, 2, 0)),
      torch::tensor({-1, 0, 127, -1, -1, 128}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      layer::localize_kv_shard_slots(slots, KVShardLayout(128, 2, 1)),
      torch::tensor({-1, -1, -1, 0, 127, -1}, torch::kInt32)));
  EXPECT_EQ(layer::localize_kv_shard_slots(torch::empty({0}),
                                           KVShardLayout(128, 2, 0))
                .numel(),
            0);
  EXPECT_FALSE(
      layer::localize_kv_shard_slots(torch::Tensor(), KVShardLayout(128, 2, 0))
          .defined());
}

}  // namespace

TEST(CacheLayoutBuilderTest, PhysicalHeadWidthControlsBothCacheShapes) {
  ModelArgs model_args;
  model_args.head_dim(96).kv_cache_storage_head_dim(128).n_heads(32).n_kv_heads(
      32);
  KVCacheCapacity capacity;
  capacity.n_blocks(8).block_size(16);

  const KVCacheShape shape(capacity, model_args, /*world_size=*/2);
  const std::vector<int64_t> expected = {8, 16, 16, 128};
  EXPECT_EQ(shape.key_cache_shape(), expected);
  EXPECT_EQ(shape.value_cache_shape(), expected);
  EXPECT_EQ(model_args.head_dim(), 96);
}

TEST(CacheLayoutBuilderTest, DefaultCacheWidthRetainsLogicalHeadWidth) {
  ModelArgs model_args;
  model_args.head_dim(128).n_heads(32).n_kv_heads(32);
  KVCacheCapacity capacity;
  capacity.n_blocks(8).block_size(16);

  const KVCacheShape shape(capacity, model_args, /*world_size=*/2);
  const std::vector<int64_t> expected = {8, 16, 16, 128};
  EXPECT_EQ(shape.key_cache_shape(), expected);
  EXPECT_EQ(shape.value_cache_shape(), expected);
}

}  // namespace xllm
