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

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/distributed_runtime/kv_cache_allocation_codec.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/linear_state_slot_table.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_cache_layout_creator.h"

namespace xllm {
namespace {

class KVCacheAllocationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    estimate_.block_size = 16;
    estimate_.cache_size_in_bytes = 64 * 1024;
    worker_.block_size(16);
  }

  void send(const KVCachePlan& plan) {
    const auto allocation =
        plan.bind(KVCacheShape(plan.capacity, *plan.capacity.model_layout()));
    proto::AllocateKVCacheRequest wire;
    const Status status = codec_.encode(allocation, &wire);
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(request_.ParseFromString(wire.SerializeAsString()));
  }

  void bind(const proto::AllocateKVCacheRequest& request,
            const ModelArgs& args,
            KVCacheAllocation& allocation) {
    auto& shape = allocation.shape;
    ASSERT_TRUE(request.has_allocation());
    ASSERT_TRUE(codec_.decode(request, &shape).ok());
    const ParallelArgs parallel(
        /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
    const auto layout = try_create_worker_cache_layout(
        args,
        worker_,
        parallel,
        shape,
        estimate_.dtype,
        request.allocation().use_npu_nz_layout());
    ASSERT_TRUE(layout);
    ASSERT_TRUE(shape.matches_layout(*layout));
    const Status status = codec_.validate(request.allocation(), *layout);
    ASSERT_TRUE(status.ok()) << status.message();
    allocation.layout = layout;
  }

  KVCacheEstimateOptions estimate_;
  runtime::Options worker_;
  KVCacheAllocationCodec codec_;
  proto::AllocateKVCacheRequest request_;
};

TEST_F(KVCacheAllocationTest, SharedDraftBindsLocalLayersInTargetArena) {
  ModelArgs draft;
  draft.n_layers(1).n_heads(4).n_kv_heads(2).head_dim(16);
  ModelArgs target = draft;
  target.model_type("qwen3_5_text")
      .n_layers(2)
      .layer_types({"linear_attention", "full_attention"})
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(4)
      .linear_conv_kernel_dim(3)
      .mamba_ssm_dtype("float32");
  KVCachePlan plan;
  auto draft_estimate = estimate_;
  draft_estimate.cache_namespace = CacheNamespace::SPEC_DRAFT;
  plan.draft_capacity = estimate_kv_cache_capacity(draft, draft_estimate);
  estimate_.enable_shared_kv_cache = true;
  estimate_.num_speculative_tokens = 1;
  plan.capacity = estimate_speculative_kv_cache_capacity(
      estimate_kv_cache_capacity(target, estimate_), *plan.draft_capacity);
  ASSERT_NO_FATAL_FAILURE(send(plan));

  KVCacheAllocation main_cache;
  ASSERT_NO_FATAL_FAILURE(bind(request_, target, main_cache));
  ASSERT_TRUE(request_.has_draft());
  worker_.cache_namespace(CacheNamespace::SPEC_DRAFT);
  KVCacheAllocation draft_cache;
  ASSERT_NO_FATAL_FAILURE(bind(request_.draft(), draft, draft_cache));
  const auto& target_shape = main_cache.shape;
  const auto& draft_shape = draft_cache.shape;
  ASSERT_EQ(draft_shape.shared_draft_layers(), 1);
  EXPECT_EQ(draft_shape.shared_slab_count(), 0);
  EXPECT_EQ(draft_shape.key_cache_shape(), target_shape.key_cache_shape());
  ASSERT_TRUE(main_cache.can_bind_draft(draft_cache));
  auto wrong_layers = request_.draft().kv_cache_shape();
  wrong_layers.set_shared_draft_layers(2);
  EXPECT_FALSE(main_cache.can_bind_draft(
      {KVCacheShape::from_proto(wrong_layers), draft_cache.layout}));

  KVCacheCreateOptions target_options(*main_cache.layout);
  KVCacheCreateOptions draft_options(*draft_cache.layout);
  const auto arena =
      create_static_kv_tensor_allocator(target_shape, target_options);
  const auto layout =
      std::shared_ptr<const StaticKVLayout>(arena, &arena->layout());
  const auto pages = std::make_shared<LinearStateSlotTable>(
      layout->num_slots(), layout->full_layer_count(), torch::kCPU);
  target_options.static_layout(layout)
      .tensor_allocator(arena)
      .full_block_slot_table(pages)
      .linear_state_slot_table(std::make_shared<LinearStateSlotTable>(
          layout->num_slots(), layout->num_linear_groups(), torch::kCPU));
  draft_options.static_layout(layout)
      .tensor_allocator(create_static_draft_kv_tensor_allocator(arena))
      .full_block_slot_table(pages)
      .shared_draft_cache(true);
  std::vector<KVCache> target_caches;
  std::vector<KVCache> draft_caches;
  allocate_kv_caches(target_caches, target_shape, target_options);
  allocate_kv_caches(draft_caches, draft_shape, draft_options);
  ASSERT_EQ(target_caches.size(), 2u);
  ASSERT_EQ(draft_caches.size(), 1u);

  const auto& state = target_caches[0];
  const auto& full = target_caches[1];
  const auto& prediction = draft_caches[0];
  EXPECT_EQ(state.get_ssm_cache().scalar_type(), torch::kFloat32);
  EXPECT_EQ(state.linear_checkpoint_stride(), 2);
  const auto key = prediction.get_k_cache();
  EXPECT_EQ(key.storage().nbytes(), plan.capacity.cache_size_in_bytes());
  EXPECT_TRUE(key.is_alias_of(state.get_conv_cache()));
  EXPECT_TRUE(key.is_alias_of(full.get_k_cache()));
  full.update_full_block_rows({1, 4});
  EXPECT_EQ(prediction.physical_row_index(1, KVCacheTensorRole::KEY), 4);
  EXPECT_NE(key[4].data_ptr(), full.get_k_cache()[4].data_ptr());
  EXPECT_NE(key[4].data_ptr(), prediction.get_v_cache()[4].data_ptr());
}

TEST_F(KVCacheAllocationTest,
       GroupedDraftSharesPoolCountsWithIndependentLayers) {
  ModelArgs target;
  target.model_type("deepseek_v41")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 1, 2})
      .kv_source_layer_ids({0, 2})
      .index_source_layer_ids({0, 1, 2});
  ModelArgs draft = target;
  draft.n_layers(1)
      .compress_ratios({1})
      .kv_source_layer_ids({0})
      .index_source_layer_ids({0});
  CacheLayoutOptions options;
  options.block_size = 128;
  worker_.block_size(128);
  KVCachePlan plan;
  plan.capacity
      .model_layout(std::make_shared<ModelCacheLayout>(target, options))
      .swa_count(8)
      .c1_count(4)
      .c2_count(2);
  options.cache_namespace = CacheNamespace::SPEC_DRAFT;
  auto& capacity = plan.draft_capacity.emplace();
  capacity.model_layout(std::make_shared<ModelCacheLayout>(draft, options))
      .swa_count(1);
  ASSERT_NO_FATAL_FAILURE(send(plan));
  KVCacheAllocation main_cache;
  ASSERT_NO_FATAL_FAILURE(bind(request_, target, main_cache));
  worker_.cache_namespace(CacheNamespace::SPEC_DRAFT);
  KVCacheAllocation draft_cache;
  ASSERT_NO_FATAL_FAILURE(bind(request_.draft(), draft, draft_cache));
  EXPECT_EQ(draft_cache.layout->num_layers(), 1);
  EXPECT_EQ(draft_cache.shape.key_cache_shape(),
            (std::vector<int64_t>{8, 4, 2}));
  EXPECT_TRUE(main_cache.can_bind_draft(draft_cache));
  auto changed = request_.draft().kv_cache_shape();
  changed.set_key_cache_shape(2, 1);
  draft_cache.shape = KVCacheShape::from_proto(changed);
  EXPECT_FALSE(main_cache.can_bind_draft(draft_cache));
}

#if defined(USE_NPU)
TEST_F(KVCacheAllocationTest, SharedKPoolBindsDraftTailToTargetSlots) {
  ModelArgs target;
  target.model_type("glm5_next")
      .n_layers(1)
      .n_heads(1)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(16)
      .index_kpool(4)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true);
  estimate_.max_seqs_per_batch = 3;
  estimate_.num_speculative_tokens = 2;
  const auto capacity = estimate_kv_cache_capacity(target, estimate_);
  ASSERT_EQ(capacity.kpool_tail_len(), 6);

  ModelArgs draft = target;
  draft.model_type("glm5_next_mtp");
  auto draft_estimate = estimate_;
  draft_estimate.cache_namespace = CacheNamespace::SPEC_DRAFT;
  draft_estimate.max_seqs_per_batch = 1;
  draft_estimate.shared_kpool_tail_len = capacity.kpool_tail_len();
  worker_.cache_namespace(CacheNamespace::SPEC_DRAFT);
  for (const int32_t pool : {4, 8}) {
    SCOPED_TRACE(pool);
    draft.index_kpool(pool);
    KVCachePlan plan;
    plan.draft_capacity = estimate_kv_cache_capacity(draft, draft_estimate);
    plan.capacity =
        estimate_speculative_kv_cache_capacity(capacity, *plan.draft_capacity);
    ASSERT_NO_FATAL_FAILURE(send(plan));

    KVCacheAllocation draft_cache;
    ASSERT_NO_FATAL_FAILURE(bind(request_.draft(), draft, draft_cache));
    const auto& shape = draft_cache.shape;
    EXPECT_EQ(shape.kpool_layout(), KPoolCacheLayout::COMPRESSED_WITH_TAIL);
    const std::vector<int64_t> tail{
        capacity.num_linear_state_blocks(), 2, pool == 4 ? 6 : 8, 16};
    EXPECT_EQ(shape.kpool_tail_shape(), tail);
    const std::vector<int64_t> history{
        plan.capacity.n_blocks(), pool == 4 ? 4 : 2, 1, 16};
    EXPECT_EQ(shape.index_cache_shape(), history);
  }
}

TEST_F(KVCacheAllocationTest, NegotiatedPackingOverridesWorkerPrefixSetting) {
  ModelArgs args;
  args.model_type("deepseek_v3")
      .n_layers(1)
      .enable_mla(true)
      .kv_lora_rank(32)
      .qk_rope_head_dim(16);
  for (const bool nz : {false, true}) {
    SCOPED_TRACE(nz);
    estimate_.use_npu_nz_layout = nz;
    worker_.enable_prefix_cache(!nz);
    KVCachePlan plan;
    plan.capacity = estimate_kv_cache_capacity(args, estimate_);
    ASSERT_NO_FATAL_FAILURE(send(plan));

    KVCacheAllocation allocation;
    ASSERT_NO_FATAL_FAILURE(bind(request_, args, allocation));
    const KVCacheCreateOptions options(*allocation.layout);
    EXPECT_EQ(options.use_npu_nz_layout(), nz);
    const auto expected =
        nz ? std::vector<int64_t>{plan.capacity.n_blocks(), 2, 16, 16}
           : std::vector<int64_t>{plan.capacity.n_blocks(), 16, 1, 32};
    EXPECT_EQ(allocation.shape.key_cache_shape(), expected);
  }
}
#endif

}  // namespace
}  // namespace xllm
