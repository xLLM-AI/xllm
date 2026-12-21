/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_cache_layout_creator.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

constexpr int64_t kBlockCount = 2;
constexpr int64_t kBlockSize = 4;
constexpr int64_t kLayerCount = 1;

ModelArgs make_model_args() {
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(kLayerCount)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  return model_args;
}

KVCacheShape make_cache_shape(const ModelArgs& model_args) {
  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);
  return KVCacheShape(capacity, model_args, /*world_size=*/1);
}

KVCacheCreateOptions make_create_options(const torch::Device& device) {
  KVCacheCreateOptions create_options;
  create_options.device(device).dtype(torch::kFloat32).num_layers(kLayerCount);
  return create_options;
}

runtime::Options make_runtime_options(double host_blocks_factor) {
  runtime::Options options;
  options.model_id("test_model")
      .block_size(kBlockSize)
      .host_blocks_factor(host_blocks_factor)
      .world_size(1)
      .dp_size(1)
      .cp_size(1);
  return options;
}

#if defined(USE_NPU)
TEST(WorkerCacheLayoutTest, UsesExplicitPrefixOptionForNzFormat) {
  const KVCacheConfig saved = KVCacheConfig::get_instance();
  ScopeGuard restore([&saved]() { KVCacheConfig::get_instance() = saved; });
  ModelArgs args = make_model_args();
  args.model_type("deepseek_v3_mtp")
      .enable_mla(true)
      .kv_lora_rank(130)
      .qk_rope_head_dim(18);
  runtime::Options options = make_runtime_options(/*host_blocks_factor=*/0.0);
  options.cache_namespace(CacheNamespace::SPEC_DRAFT);
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  for (const bool enable_prefix_cache : {false, true}) {
    SCOPED_TRACE(enable_prefix_cache);
    options.enable_prefix_cache(enable_prefix_cache);
    KVCacheConfig::get_instance().enable_prefix_cache(!enable_prefix_cache);
    KVCacheCapacity capacity;
    capacity.n_blocks(kBlockCount).block_size(kBlockSize);
    CacheLayoutOptions layout_options;
    layout_options.block_size = kBlockSize;
    layout_options.use_npu_nz_layout = enable_prefix_cache;
    const KVCacheShape shape(capacity, ModelCacheLayout(args, layout_options));
    const auto layout = try_create_worker_cache_layout(
        args, options, parallel_args, shape, torch::kBFloat16);
    ASSERT_TRUE(layout);
    const KVCacheCreateOptions create_options(*layout);
    EXPECT_EQ(layout->use_npu_nz_layout(), enable_prefix_cache);
    EXPECT_EQ(create_options.use_npu_nz_layout(), enable_prefix_cache);
    const KVCacheShape worker_shape(capacity, *layout);
    EXPECT_EQ(worker_shape.key_cache_shape(), shape.key_cache_shape());
    EXPECT_EQ(worker_shape.value_cache_shape(), shape.value_cache_shape());
  }
}
#endif

TEST(WorkerCacheLayoutTest, LayerwiseSplitOnlyAppliesToTheTarget) {
  ModelArgs args = make_model_args();
  args.n_layers(4)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(8)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3)
      .layer_types({"linear_attention",
                    "full_attention",
                    "full_attention",
                    "linear_attention"});
  ParallelArgs parallel_args(
      /*rank=*/3, /*world_size=*/4, /*process_group=*/nullptr);
  parallel_args.layerwise_split_size(2);
  auto options = make_runtime_options(/*host_blocks_factor=*/0.0);
  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount)
      .block_size(kBlockSize)
      .num_linear_state_blocks(3);
  const KVCacheShape shape(capacity, args, parallel_args.world_size());
  const auto target = try_create_worker_cache_layout(
      args, options, parallel_args, shape, torch::kBFloat16);
  ASSERT_TRUE(target);
  EXPECT_EQ(target->layer_mask_for_rank(parallel_args.rank()),
            (std::vector<bool>{true, true, false, true}));
  EXPECT_EQ(target->full_layer_mask(),
            (std::vector<bool>{false, true, true, false}));
  options.cache_namespace(CacheNamespace::SPEC_DRAFT);
  const auto draft = try_create_worker_cache_layout(
      args, options, parallel_args, shape, torch::kBFloat16);
  ASSERT_TRUE(draft);
  EXPECT_TRUE(draft->layer_mask_for_rank(parallel_args.rank()).empty());
}

class TestHierarchyWorker final : public LLMWorkerImpl {
 public:
  TestHierarchyWorker(const ParallelArgs& parallel_args,
                      const torch::Device& device,
                      const runtime::Options& options,
                      const ModelArgs& model_args)
      : LLMWorkerImpl(parallel_args, device, options) {
    dtype_ = torch::kFloat32;
    context_ =
        ModelContext(parallel_args,
                     model_args,
                     QuantArgs(),
                     torch::TensorOptions().dtype(dtype_).device(device));
  }

  void initialize_hierarchy_cache(const KVCacheShape& cache_shape,
                                  const KVCacheCreateOptions& create_options) {
    cache_layout_ = try_create_worker_cache_layout(context_.get_model_args(),
                                                   options_,
                                                   parallel_args_,
                                                   cache_shape,
                                                   dtype_);
    allocate_kv_caches(kv_caches_, cache_shape, create_options);
    init_hierarchy_kv_transfer(cache_shape, create_options);
  }

  std::shared_ptr<HierarchyKVTransfer> recreate_hierarchy_transfer() {
    std::shared_ptr<HierarchyKVTransfer> transfer =
        create_hierarchy_kv_transfer(*compute_stream_);
    register_hierarchy_kv_cache(*transfer);
    transfer->finalize_registration();
    return transfer;
  }
};

class WorkerHierarchyKVTransferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Platform::device_count() < 1) {
      GTEST_SKIP()
          << "An accelerator device is required for hierarchy KV transfer.";
    }

    device_ = std::make_unique<Device>(/*device_index=*/0);
    device_->set_device();
    device_->init_device_context();
  }

  std::unique_ptr<Device> device_;
};

TEST_F(WorkerHierarchyKVTransferTest, DisabledHostCacheKeepsTransferUnbound) {
  const ModelArgs model_args = make_model_args();
  const KVCacheShape cache_shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  TestHierarchyWorker worker(parallel_args,
                             device_->unwrap(),
                             make_runtime_options(/*host_blocks_factor=*/0.0),
                             model_args);
  worker.initialize_hierarchy_cache(cache_shape, create_options);

  EXPECT_EQ(worker.get_hierarchy_kv_transfer(), nullptr);

  std::vector<BlockTransferInfo> transfer_info = {
      BlockTransferInfo(/*src_block_id=*/0, /*dst_block_id=*/1)};
  EXPECT_EQ(worker.transfer_kv_blocks(/*batch_id=*/1, transfer_info), 0U);
  Slice<BlockTransferInfo> transfer_slice(transfer_info);
  EXPECT_TRUE(worker.prefetch_kv_blocks(transfer_slice).hasError());
}

TEST_F(WorkerHierarchyKVTransferTest, RequiredRestoreRejectsMissingManager) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const ModelArgs model_args = make_model_args();
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  TestHierarchyWorker worker(parallel_args,
                             device_->unwrap(),
                             make_runtime_options(/*host_blocks_factor=*/0.0),
                             model_args);
  ModelParams params;
  params.meta.batch_id = 91;
  worker.set_hierarchy_layer_synchronizer(params);
  EXPECT_EQ(params.parallel.layer_wise_load_synchronizer, nullptr);
  params.meta.requires_host_restore = true;
  EXPECT_DEATH(worker.set_hierarchy_layer_synchronizer(params),
               "Missing Host restore manager");
}

TEST_F(WorkerHierarchyKVTransferTest,
       SharedTransferCanBeClearedAndRecreatedFromSavedContext) {
  const ModelArgs model_args = make_model_args();
  const KVCacheShape cache_shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  TestHierarchyWorker worker(parallel_args,
                             device_->unwrap(),
                             make_runtime_options(/*host_blocks_factor=*/2.0),
                             model_args);
  worker.initialize_hierarchy_cache(cache_shape, create_options);

  std::shared_ptr<HierarchyKVTransfer> transfer =
      worker.get_hierarchy_kv_transfer();
  ASSERT_NE(transfer, nullptr);
  EXPECT_EQ(transfer.use_count(), 2);
  std::weak_ptr<HierarchyKVTransfer> original_transfer = transfer;
  transfer.reset();
  EXPECT_EQ(original_transfer.use_count(), 1);

  worker.clear_hierarchy_kv_transfer();
  EXPECT_TRUE(original_transfer.expired());
  worker.clear_hierarchy_kv_transfer();

  std::shared_ptr<HierarchyKVTransfer> recreated_transfer =
      worker.recreate_hierarchy_transfer();
  ASSERT_NE(recreated_transfer, nullptr);
  EXPECT_EQ(worker.get_hierarchy_kv_transfer(), nullptr);
  HierarchyKVTransfer* recreated_transfer_ptr = recreated_transfer.get();
  worker.set_hierarchy_kv_transfer(recreated_transfer);
  EXPECT_EQ(worker.get_hierarchy_kv_transfer().get(), recreated_transfer_ptr);
  recreated_transfer.reset();
  EXPECT_EQ(worker.get_hierarchy_kv_transfer().use_count(), 2);
  worker.clear_hierarchy_kv_transfer();
}

TEST_F(WorkerHierarchyKVTransferTest, WorkerDestructionReleasesOwnedTransfer) {
  const ModelArgs model_args = make_model_args();
  const KVCacheShape cache_shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  std::weak_ptr<HierarchyKVTransfer> owned_transfer;

  {
    auto worker = std::make_unique<TestHierarchyWorker>(
        parallel_args,
        device_->unwrap(),
        make_runtime_options(/*host_blocks_factor=*/2.0),
        model_args);
    worker->initialize_hierarchy_cache(cache_shape, create_options);
    std::shared_ptr<HierarchyKVTransfer> transfer =
        worker->get_hierarchy_kv_transfer();
    ASSERT_NE(transfer, nullptr);
    owned_transfer = transfer;
    transfer.reset();
    EXPECT_EQ(owned_transfer.use_count(), 1);
  }

  EXPECT_TRUE(owned_transfer.expired());
}

}  // namespace

}  // namespace xllm
