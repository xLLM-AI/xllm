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

#include "core/kv_cache/storage/vmm_kv_registry.h"

#include <acl/acl.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/allocator/virtual_memory/shared_physical_page_mapping.h"
#include "core/kv_cache/layout/cache_allocation_row.h"
#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/vmm_kv_tensor_allocator.h"
#include "core/platform/vmm_api.h"
#include "tests/core/kv_cache/deepseek_v41_flash_args.h"
#include "tests/npu_test_environment.h"

namespace xllm {
namespace {

using Role = KVCacheTensorRole;

constexpr size_t kPoolPages = 4;
constexpr int64_t kBlockSize = 128;
constexpr int64_t kLatentSize = 512;
constexpr int64_t kRopeSize = 64;
constexpr int64_t kIndexSize = 128;

void capture_copy(c10_npu::NPUGraph& graph,
                  aclrtStream stream,
                  const torch::Tensor& source,
                  const torch::Tensor& destination) {
  graph.capture_begin(
      c10_npu::graph_pool_handle(),
      aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL);
  const aclError status = aclrtMemcpyAsync(destination.data_ptr(),
                                           destination.nbytes(),
                                           source.data_ptr(),
                                           source.nbytes(),
                                           ACL_MEMCPY_DEVICE_TO_DEVICE,
                                           stream);
  graph.capture_end();
  ASSERT_EQ(status, ACL_SUCCESS);
}

void fill_block_pattern(const torch::Tensor& tensor,
                        int64_t block_id,
                        uint8_t pattern) {
  const size_t block_bytes =
      static_cast<size_t>(tensor.stride(/*dim=*/0)) * tensor.element_size();
  auto* block_ptr = static_cast<uint8_t*>(tensor.data_ptr()) +
                    static_cast<size_t>(block_id) * block_bytes;
  const std::vector<uint8_t> expected(block_bytes, pattern);
  ASSERT_EQ(aclrtMemcpy(block_ptr,
                        block_bytes,
                        expected.data(),
                        block_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
}

void expect_block_pattern(const torch::Tensor& tensor,
                          int64_t block_id,
                          uint8_t pattern) {
  SCOPED_TRACE(block_id);
  const size_t block_bytes =
      static_cast<size_t>(tensor.stride(/*dim=*/0)) * tensor.element_size();
  const auto* block_ptr = static_cast<const uint8_t*>(tensor.data_ptr()) +
                          static_cast<size_t>(block_id) * block_bytes;
  std::vector<uint8_t> actual(block_bytes);
  ASSERT_EQ(aclrtMemcpy(actual.data(),
                        block_bytes,
                        block_ptr,
                        block_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
  EXPECT_EQ(actual, std::vector<uint8_t>(block_bytes, pattern));
}

void expect_global_block_pattern(const SharedPhysicalPageMapping& mapping,
                                 uint64_t global_offset,
                                 const torch::Tensor& tensor,
                                 uint8_t pattern) {
  const size_t block_bytes =
      static_cast<size_t>(tensor.stride(/*dim=*/0)) * tensor.element_size();
  ASSERT_LE(global_offset, mapping.total_size());
  ASSERT_LE(block_bytes, mapping.total_size() - global_offset);
  const auto* block_ptr =
      static_cast<const uint8_t*>(mapping.base_vaddr()) + global_offset;
  std::vector<uint8_t> actual(block_bytes);
  ASSERT_EQ(aclrtMemcpy(actual.data(),
                        block_bytes,
                        block_ptr,
                        block_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
  EXPECT_EQ(actual, std::vector<uint8_t>(block_bytes, pattern));
}

class KVCacheMemoryEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    testing::init_npu_test_runtime();
    google::InitGoogleLogging("vmm_kv_registry_test");
  }

  void TearDown() override {
    testing::finalize_npu_test_runtime();
    google::ShutdownGoogleLogging();
  }
};

::testing::Environment* const kEnvironment =
    ::testing::AddGlobalTestEnvironment(new KVCacheMemoryEnvironment);

class RecordingForwardingKVTensorAllocator final : public KVTensorAllocator {
 public:
  explicit RecordingForwardingKVTensorAllocator(
      std::shared_ptr<KVTensorAllocator> delegate)
      : delegate_(std::move(delegate)) {}

  void begin_layer(int64_t layer_id) override {
    delegate_->begin_layer(layer_id);
  }

  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    roles_.emplace_back(role);
    tensors_.emplace_back(delegate_->allocate(role, shape, dtype, device));
    return tensors_.back();
  }

  const std::vector<KVCacheTensorRole>& roles() const { return roles_; }
  const std::vector<torch::Tensor>& tensors() const { return tensors_; }

 private:
  std::shared_ptr<KVTensorAllocator> delegate_;
  std::vector<KVCacheTensorRole> roles_;
  std::vector<torch::Tensor> tensors_;
};

class VmmKVRegistryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    uint32_t device_count = 0;
    ASSERT_EQ(aclrtGetDeviceCount(&device_count), ACL_SUCCESS);
    if (device_count == 0) {
      GTEST_SKIP() << "No NPU device available";
    }
    ASSERT_EQ(aclrtSetDevice(/*device_id=*/0), ACL_SUCCESS);
    page_size_ = vmm::get_recommended_granularity(device_.index());
    ASSERT_GT(page_size_, 0);
    auto& pool = PhysicalPagePool::get_instance();
    pool.init(device_, pool_pages(), page_size_);
    resources_initialized_ = true;
    ASSERT_EQ(pool.num_available(), pool_pages());
    registry_.init(device_, page_size_);
  }

  void TearDown() override {
    if (!resources_initialized_) {
      return;
    }
    registry_.clear();
    auto& pool = PhysicalPagePool::get_instance();
    EXPECT_EQ(pool.num_available(), pool_pages());
    EXPECT_TRUE(pool.reset());
  }

  void create_model(const std::string& model_id, int64_t num_layers) {
    const std::vector<int64_t> dims{static_cast<int64_t>(page_size_)};
    registry_.create_k_tensors(model_id, dims, torch::kUInt8, num_layers);
    registry_.create_v_tensors(model_id, dims, torch::kUInt8, num_layers);
  }

  torch::Tensor create_shared_page_partition(VmmKVPartition partition) {
    const std::vector<int64_t> shape{4, static_cast<int64_t>(page_size_ / 2)};
    auto keys = registry_.create_tensors("model",
                                         partition,
                                         Role::KEY,
                                         shape,
                                         torch::kUInt8,
                                         /*num_layers=*/1,
                                         /*layer_owned=*/{});
    registry_.create_tensors("model",
                             partition,
                             Role::VALUE,
                             shape,
                             torch::kUInt8,
                             /*num_layers=*/1,
                             /*layer_owned=*/{});
    return keys.front();
  }

  virtual size_t pool_pages() const { return kPoolPages; }

  const torch::Device device_{"npu:0"};
  VmmKVRegistry registry_;
  size_t page_size_ = 0;
  bool resources_initialized_ = false;
};

class VmmMLAKVCacheRegistryTest : public VmmKVRegistryTest {
 protected:
  size_t pool_pages() const override { return 18; }

  int64_t blocks_per_page() const {
    return static_cast<int64_t>(page_size_ /
                                (kBlockSize * kRopeSize * sizeof(uint16_t)));
  }

  std::pair<std::vector<torch::Tensor>, std::vector<torch::Tensor>>
  create_mla_model(const std::string& model_id,
                   int64_t num_blocks,
                   int64_t num_layers) {
    return {registry_.create_k_tensors(model_id,
                                       {num_blocks, kBlockSize, 1, kLatentSize},
                                       torch::kBFloat16,
                                       num_layers),
            registry_.create_v_tensors(model_id,
                                       {num_blocks, kBlockSize, 1, kRopeSize},
                                       torch::kBFloat16,
                                       num_layers)};
  }
};

class VmmIndexedKVCacheRegistryTest : public VmmKVRegistryTest {
 protected:
  size_t pool_pages() const override { return 62; }

  int64_t blocks_per_page() const {
    return static_cast<int64_t>(page_size_ /
                                (kBlockSize * kRopeSize * sizeof(uint16_t)));
  }

  std::tuple<std::vector<torch::Tensor>,
             std::vector<torch::Tensor>,
             std::vector<torch::Tensor>>
  create_indexed_model(const std::string& model_id,
                       int64_t num_blocks,
                       int64_t num_layers,
                       const std::vector<bool>& index_layer_owned) {
    auto keys =
        registry_.create_k_tensors(model_id,
                                   {num_blocks, kBlockSize, 1, kLatentSize},
                                   torch::kBFloat16,
                                   num_layers);
    auto values =
        registry_.create_v_tensors(model_id,
                                   {num_blocks, kBlockSize, 1, kRopeSize},
                                   torch::kBFloat16,
                                   num_layers);
    auto indices =
        registry_.create_index_tensors(model_id,
                                       {num_blocks, kBlockSize, 1, kIndexSize},
                                       torch::kBFloat16,
                                       num_layers,
                                       index_layer_owned);
    return {std::move(keys), std::move(values), std::move(indices)};
  }
};

TEST_F(VmmKVRegistryTest,
       PrepareRejectsDuplicateAndInvalidOffsetsWithoutAllocation) {
  create_model("model", /*num_layers=*/1);
  const size_t available = PhysicalPagePool::get_instance().num_available();
  EXPECT_TRUE(registry_.can_prepare_mapping("model", {0}));
  EXPECT_FALSE(registry_.can_prepare_mapping("missing", {0}));
  EXPECT_FALSE(registry_.can_prepare_mapping("model", {0, 0}));
  EXPECT_FALSE(registry_.can_prepare_mapping("model", {-1}));
  EXPECT_FALSE(registry_.can_prepare_mapping("model", {1}));
  EXPECT_FALSE(registry_.can_prepare_mapping(
      "model", {static_cast<offset_t>(page_size_)}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), available);
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "model", /*layer_id=*/0, /*block_id=*/0, page_size_),
            std::make_pair(UINT64_MAX, UINT64_MAX));
}

TEST_F(VmmKVRegistryTest,
       PrepareRejectsExistingMappingsWithoutChangingOwnership) {
  const std::vector<int64_t> dims{static_cast<int64_t>(2 * page_size_)};
  registry_.create_k_tensors("model", dims, torch::kUInt8, /*num_layers=*/1);
  registry_.create_v_tensors("model", dims, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(registry_.map("model", {0}));
  const auto existing = registry_.get_global_offsets_for_block(
      "model", /*layer_id=*/0, /*block_id=*/0, page_size_);
  EXPECT_FALSE(registry_.can_prepare_mapping("model", {0}));
  EXPECT_FALSE(registry_.can_prepare_mapping(
      "model", {0, static_cast<offset_t>(page_size_)}));
  EXPECT_TRUE(registry_.can_prepare_mapping(
      "model", {static_cast<offset_t>(page_size_)}));
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "model", /*layer_id=*/0, /*block_id=*/0, page_size_),
            existing);
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), kPoolPages - 2);
  ASSERT_TRUE(registry_.unmap("model", {0}));
  EXPECT_TRUE(registry_.can_prepare_mapping("model", {0}));
}

TEST_F(VmmKVRegistryTest, GraphReplaysAfterRemappingCachePages) {
  const std::vector<int64_t> shape{1, static_cast<int64_t>(page_size_)};
  auto keys = registry_.create_k_tensors(
      "model", shape, torch::kUInt8, /*num_layers=*/1);
  auto values = registry_.create_v_tensors(
      "model", shape, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(registry_.map("model", {0}));
  const auto original = registry_.get_global_offsets_for_block(
      "model", /*layer_id=*/0, /*block_id=*/0, page_size_);

  const auto stream =
      c10_npu::getStreamFromPool(/*isHighPriority=*/false, device_.index());
  c10_npu::NPUStreamGuard stream_guard(stream);
  c10_npu::NPUGraph graph;
  ASSERT_NO_FATAL_FAILURE(
      capture_copy(graph, stream.stream(), keys.front(), values.front()));
  fill_block_pattern(keys.front(), /*block_id=*/0, /*pattern=*/11);
  graph.replay();
  ASSERT_EQ(aclrtSynchronizeStream(stream.stream()), ACL_SUCCESS);
  expect_block_pattern(values.front(), /*block_id=*/0, /*pattern=*/11);

  // Occupy the original backing so replay must follow both remapped addresses.
  ASSERT_TRUE(registry_.unmap("model", {0}));
  create_model("other", /*num_layers=*/1);
  ASSERT_TRUE(registry_.map("other", {0}));
  ASSERT_TRUE(registry_.map("model", {0}));
  const auto remapped = registry_.get_global_offsets_for_block(
      "model", /*layer_id=*/0, /*block_id=*/0, page_size_);
  ASSERT_NE(remapped.first, original.first);
  ASSERT_NE(remapped.second, original.second);
  fill_block_pattern(keys.front(), /*block_id=*/0, /*pattern=*/22);
  fill_block_pattern(values.front(), /*block_id=*/0, /*pattern=*/0);
  graph.replay();
  ASSERT_EQ(aclrtSynchronizeStream(stream.stream()), ACL_SUCCESS);
  expect_block_pattern(values.front(), /*block_id=*/0, /*pattern=*/22);
}

TEST_F(VmmKVRegistryTest, ModelsKeepIndependentMappingsAndMetadata) {
  create_model("first", /*num_layers=*/1);
  create_model("second", /*num_layers=*/1);
  ASSERT_TRUE(registry_.map("first", {0}));
  ASSERT_TRUE(registry_.map("second", {0}));
  const auto first_offsets = registry_.get_global_offsets_for_block(
      "first", /*layer_id=*/0, /*block_id=*/0, page_size_);
  const auto second_offsets = registry_.get_global_offsets_for_block(
      "second", /*layer_id=*/0, /*block_id=*/0, page_size_);
  EXPECT_NE(first_offsets.first, UINT64_MAX);
  EXPECT_NE(first_offsets.second, UINT64_MAX);
  EXPECT_NE(first_offsets.first, second_offsets.first);
  EXPECT_NE(first_offsets.second, second_offsets.second);
  EXPECT_EQ(registry_.num_layers("first"), 1);
  EXPECT_FALSE(registry_.num_layers("missing").has_value());

  registry_.erase("first");
  EXPECT_FALSE(registry_.num_layers("first").has_value());
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 2);
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "second", /*layer_id=*/0, /*block_id=*/0, page_size_),
            second_offsets);
  EXPECT_FALSE(registry_.map("first", {0}));
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "first", /*layer_id=*/0, /*block_id=*/0, page_size_),
            std::make_pair(UINT64_MAX, UINT64_MAX));
}

TEST_F(VmmKVRegistryTest, ShortageDoesNotPartiallyMapAnotherModel) {
  create_model("busy", /*num_layers=*/1);
  create_model("large", /*num_layers=*/2);
  ASSERT_TRUE(registry_.map("busy", {0}));
  const auto busy_offsets = registry_.get_global_offsets_for_block(
      "busy", /*layer_id=*/0, /*block_id=*/0, page_size_);
  EXPECT_FALSE(registry_.map("large", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 2);
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "busy", /*layer_id=*/0, /*block_id=*/0, page_size_),
            busy_offsets);
  for (int64_t layer_id = 0; layer_id < 2; ++layer_id) {
    EXPECT_EQ(registry_.get_global_offsets_for_block(
                  "large", layer_id, /*block_id=*/0, page_size_),
              std::make_pair(UINT64_MAX, UINT64_MAX));
  }

  ASSERT_TRUE(registry_.unmap("busy", {0}));
  ASSERT_TRUE(registry_.map("large", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 0);
  registry_.clear();
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), kPoolPages);
  registry_.init(device_, page_size_);
  create_model("fresh", /*num_layers=*/1);
  EXPECT_TRUE(registry_.map("fresh", {0}));
}

TEST_F(VmmKVRegistryTest, TensorAllocatorUsesItsInjectedRegistry) {
  const int64_t blocks = page_size_ / sizeof(uint16_t);
  const std::vector<CacheAllocationRow> rows{
      {BlockType::KV, Role::KEY, {0, 1}, {1}, torch::kBFloat16},
      {BlockType::KV, Role::VALUE, {0, 1}, {1}, torch::kBFloat16}};
  auto allocator = create_vmm_kv_tensor_allocator(
      registry_, "model", {}, /*num_layers=*/2, rows, blocks);
  const auto bind = [&](Role role) {
    return allocator->allocate(role, {blocks, 1}, torch::kBFloat16, device_);
  };

  EXPECT_DEATH(bind(Role::KEY), "begin_layer");
  allocator->begin_layer(1);
  const auto second_key = bind(Role::KEY);
  allocator->begin_layer(0);
  const auto first_value = bind(Role::VALUE);
  const auto first_key = bind(Role::KEY);
  allocator->begin_layer(1);
  const auto second_value = bind(Role::VALUE);
  EXPECT_EQ(bind(Role::KEY).data_ptr(), second_key.data_ptr());
  EXPECT_NE(first_key.data_ptr(), second_key.data_ptr());
  EXPECT_NE(first_value.data_ptr(), second_value.data_ptr());
  ASSERT_TRUE(registry_.map("model", {0}));
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), 0);
  SharedPhysicalPageMapping mapping;
  mapping.init(device_, pool.get_all_pages(), page_size_);
  fill_block_pattern(second_key, 0, 41);
  fill_block_pattern(first_value, 0, 53);
  const auto first = registry_.get_global_offsets_for_block("model", 0, 0);
  const auto second = registry_.get_global_offsets_for_block("model", 1, 0);
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  expect_global_block_pattern(mapping, second->k_offset, second_key, 41);
  expect_global_block_pattern(mapping, first->v_offset, first_value, 53);
}

TEST_F(VmmIndexedKVCacheRegistryTest, IsolatesNamespacesAndPartitions) {
  const VmmKVPartition target{CacheNamespace::MAIN, 0};
  const VmmKVPartition other{CacheNamespace::MAIN, 1};
  const VmmKVPartition draft{CacheNamespace::SPEC_DRAFT, 0};
  const int64_t blocks = page_size_ / sizeof(uint16_t);
  const std::vector<CacheAllocationRow> rows{
      {BlockType::KV, Role::KEY, {0}, {1}, torch::kBFloat16},
      {BlockType::KV, Role::VALUE, {0}, {1}, torch::kBFloat16}};
  const auto key = [&](VmmKVPartition partition) {
    auto allocator = create_vmm_kv_tensor_allocator(
        registry_, "model", partition, /*num_layers=*/1, rows, blocks);
    allocator->begin_layer(0);
    return allocator->allocate(
        Role::KEY, {blocks, 1}, torch::kBFloat16, device_);
  };
  const auto draft_key = key(draft);
  const auto target_key = key(target);
  const auto other_key = key(other);
  EXPECT_FALSE(registry_.map("model", {0}));
  ASSERT_TRUE(registry_.map("model", {0}, target));
  ASSERT_TRUE(registry_.can_prepare_mapping("model", {0}, draft));
  ASSERT_TRUE(registry_.map("model", {0}, draft));
  ASSERT_TRUE(registry_.map("model", {0}, other));
  fill_block_pattern(target_key, 0, 11);
  fill_block_pattern(draft_key, 0, 22);
  fill_block_pattern(other_key, 0, 33);
  expect_block_pattern(target_key, 0, 11);
  expect_block_pattern(draft_key, 0, 22);
  expect_block_pattern(other_key, 0, 33);
  ASSERT_TRUE(registry_.unmap("model", {0}, target));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("model", 0, 0, target));
  EXPECT_TRUE(registry_.get_global_offsets_for_block("model", 0, 0, draft));
  expect_block_pattern(draft_key, 0, 22);
  expect_block_pattern(other_key, 0, 33);
  registry_.erase("model");
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());
}

TEST_F(VmmMLAKVCacheRegistryTest, RecurrentSlotsMapAllCheckpointRows) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  ModelArgs args;
  args.model_type("qwen3_5")
      .n_layers(2)
      .n_heads(16)
      .n_kv_heads(2)
      .head_dim(128)
      .full_attention_interval(2)
      .linear_num_key_heads(16)
      .linear_num_value_heads(16)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32")
      .layer_types({"linear_attention", "full_attention"});
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  options.linear_ssm_checkpoint_stride = 3;
  auto layout = std::make_shared<ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.n_blocks(8).num_linear_state_blocks(3);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  KVCacheCreateOptions storage(*layout);
  storage.device(device_)
      .model_id("target")
      .enable_vmm_kvcache(true)
      .tensor_allocator(create_vmm_kv_tensor_allocator(
          registry_, "target", CacheNamespace::MAIN, allocation));
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, allocation.shape, storage);
  const auto conv = caches.front().get_conv_cache();
  const auto ssm = caches.front().get_ssm_cache();
  ASSERT_EQ(conv.size(0), 3);
  ASSERT_EQ(ssm.size(0), 9);
  const VmmKVPartition state{CacheNamespace::MAIN,
                             layout->recurrent_partition()->id().ordinal};
  const VmmKVPartition history{CacheNamespace::MAIN,
                               layout->paged_partition()->id().ordinal};
  const auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), pool_pages());
  EXPECT_FALSE(registry_.map_blocks("target", state, {3}));
  // Each snapshot uses half a page. Slot 1 spans SSM pages 1 and 2.
  ASSERT_TRUE(registry_.map_blocks("target", state, {1}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 3);
  fill_block_pattern(conv, 1, 21);
  fill_block_pattern(ssm, 3, 31);
  fill_block_pattern(ssm, 5, 51);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("target", 1, 1, history));
  // Padding shares one SSM page and one Conv page with the live state.
  ASSERT_TRUE(registry_.map_blocks("target", state, {0}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 4);
  fill_block_pattern(conv, 0, 91);
  fill_block_pattern(ssm, 2, 92);
  ASSERT_TRUE(registry_.unmap_blocks("target", state, {0}));
  ASSERT_TRUE(registry_.map_blocks("target", state, {0}));
  expect_block_pattern(conv, 0, 0);
  expect_block_pattern(ssm, 2, 0);
  ASSERT_TRUE(registry_.map_blocks("target", history, {1, 7}));
  fill_block_pattern(caches.back().get_k_cache(), 1, 61);
  ASSERT_TRUE(registry_.unmap_blocks("target", history, {1, 7}));
  expect_block_pattern(conv, 1, 21);
  expect_block_pattern(ssm, 3, 31);
  expect_block_pattern(ssm, 5, 51);
  ASSERT_TRUE(registry_.unmap_blocks("target", state, {1}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 3);
  ASSERT_TRUE(registry_.unmap_blocks("target", state, {0}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmMLAKVCacheRegistryTest, HybridGroupMapsDraftHistoryByNamespace) {
  const VmmKVPartition history{CacheNamespace::MAIN, 0};
  const VmmKVPartition state{CacheNamespace::MAIN, 1};
  const VmmKVPartition draft{CacheNamespace::SPEC_DRAFT, 0};
  const auto tensor =
      [&](const std::string& model, VmmKVPartition partition, Role role) {
        return registry_
            .create_tensors(model,
                            partition,
                            role,
                            {2, static_cast<int64_t>(page_size_)},
                            torch::kUInt8,
                            /*num_layers=*/1,
                            /*layer_owned=*/{})
            .front();
      };
  const auto target_key = tensor("target", history, Role::KEY);
  tensor("target", history, Role::VALUE);
  const auto conv = tensor("target", state, Role::CONV);
  tensor("target", state, Role::SSM);
  const auto draft_key = tensor("draft", draft, Role::KEY);
  tensor("draft", draft, Role::VALUE);
  ASSERT_TRUE(registry_.bind_mapping_group("target", {"target", "draft"}));
  EXPECT_FALSE(registry_.map("draft", {0}));
  EXPECT_FALSE(registry_.map_blocks("target", history, {1}));
  EXPECT_FALSE(registry_.map_blocks("draft", draft, {1}));
  EXPECT_FALSE(registry_.count_missing_pages("draft", {{draft, {1}}}));
  EXPECT_FALSE(registry_.count_missing_pages("target", {{draft, {1}}}));
  const VmmKVBlocks batch{{history, {1}}, {state, {1}}};
  EXPECT_EQ(registry_.count_missing_pages("target", batch), 6u);
  EXPECT_FALSE(registry_.map_block_batch("target", batch, 5));
  ASSERT_TRUE(registry_.map_block_batch("target", batch, 6));
  fill_block_pattern(target_key, 1, 10);
  fill_block_pattern(draft_key, 1, 20);
  fill_block_pattern(conv, 1, 30);
  expect_block_pattern(target_key, 1, 10);
  expect_block_pattern(draft_key, 1, 20);
  EXPECT_EQ(registry_.unmap_block_batch("target", {{history, {1}}}), 4u);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("draft", 0, 1, draft));
  expect_block_pattern(conv, 1, 30);
  registry_.erase("draft");
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, RejectsIncompatibleBlockGroupBeforeBinding) {
  const VmmKVPartition state{CacheNamespace::MAIN, 1};
  const VmmKVPartition other{CacheNamespace::SPEC_DRAFT, 1};
  const auto create = [&](const std::string& model_id,
                          VmmKVPartition partition,
                          Role role,
                          int64_t slots) {
    registry_.create_tensors(model_id,
                             partition,
                             role,
                             {slots, static_cast<int64_t>(page_size_)},
                             torch::kUInt8,
                             /*num_layers=*/1,
                             /*layer_owned=*/{});
  };
  create("target", state, Role::CONV, 2);
  create("target", state, Role::SSM, 2);
  create("draft", other, Role::KEY, 2);
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target", "draft"}));
  registry_.erase("draft");
  create("draft", other, Role::CONV, 1);
  create("draft", other, Role::SSM, 1);
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target", "draft"}));
  // Neither rejection should have attached the original model to a group.
  ASSERT_TRUE(registry_.map_blocks("target", state, {1}));
  EXPECT_TRUE(registry_.unmap_blocks("target", state, {1}));
}

TEST_F(VmmMLAKVCacheRegistryTest, PackedMlaGroupSharesPagesAcrossBlocks) {
  const VmmKVPartition main{CacheNamespace::MAIN, 0};
  const VmmKVPartition draft{CacheNamespace::SPEC_DRAFT, 0};
  const auto create_scale = [&](const std::string& model,
                                CacheNamespace cache_namespace) {
    ModelArgs args;
    args.model_type(cache_namespace == CacheNamespace::MAIN ? "glm_moe_dsa"
                                                            : "glm_moe_dsa_mtp")
        .enable_mla(true)
        .n_layers(1)
        .n_heads(8)
        .n_kv_heads(2)
        .head_dim(192)
        .kv_lora_rank(kLatentSize)
        .qk_rope_head_dim(kRopeSize)
        .index_n_heads(1)
        .index_head_dim(kIndexSize)
        .index_topk(4);
    CacheLayoutOptions options;
    options.block_size = kBlockSize;
    options.cache_namespace = cache_namespace;
    options.kv_cache_dtype = "int8";
    options.indexer_cache_dtype = "int8";
    const ModelCacheLayout layout(args, options);
    auto allocator = create_vmm_kv_tensor_allocator(
        registry_, model, cache_namespace, layout, /*num_blocks=*/3);
    allocator->begin_layer(0);
    return allocator->allocate(
        Role::INDEX_SCALE, {3, kBlockSize, 1}, torch::kFloat16, device_);
  };
  const auto target_scale = create_scale("target", main.cache_namespace);
  const auto draft_scale = create_scale("draft", draft.cache_namespace);
  ASSERT_TRUE(registry_.bind_mapping_group("target", {"target", "draft"}));

  // Each model owns one packed K/V page, one index and one scale page.
  const auto& pool = PhysicalPagePool::get_instance();
  const VmmKVBlocks first{{main, {1}}};
  EXPECT_EQ(registry_.count_missing_pages("target", first), 6u);
  ASSERT_TRUE(registry_.map_block_batch("target", first, 6));
  EXPECT_EQ(pool.num_available(), pool_pages() - 6);
  expect_block_pattern(target_scale, 1, 0);
  expect_block_pattern(draft_scale, 1, 0);
  fill_block_pattern(target_scale, 1, 11);
  fill_block_pattern(draft_scale, 1, 22);

  const VmmKVBlocks second{{main, {2}}};
  EXPECT_EQ(registry_.count_missing_pages("target", second), 0u);
  ASSERT_TRUE(registry_.map_block_batch("target", second, 0));
  expect_block_pattern(target_scale, 1, 11);
  expect_block_pattern(draft_scale, 1, 22);
  EXPECT_EQ(registry_.unmap_block_batch("target", first), 0u);
  EXPECT_EQ(registry_.unmap_block_batch("target", second), 6u);
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, TensorViewsReuseTheirPhysicalRow) {
  const int64_t blocks = page_size_ / (2 * sizeof(uint16_t));
  const std::vector<CacheAllocationRow> rows{
      {BlockType::KV,
       Role::KEY,
       {0},
       {2},
       torch::kBFloat16,
       1,
       CachePacking::PLAIN,
       {{Role::INDEX, 1, 1}}},
      {BlockType::KV, Role::VALUE, {0}, {2}, torch::kBFloat16}};
  auto allocator = create_vmm_kv_tensor_allocator(
      registry_, "model", {}, /*num_layers=*/1, rows, blocks);
  allocator->begin_layer(0);
  const auto view =
      allocator->allocate(Role::INDEX, {blocks, 1}, torch::kBFloat16, device_);
  const auto key =
      allocator->allocate(Role::KEY, {blocks, 2}, torch::kBFloat16, device_);
  ASSERT_TRUE(registry_.map("model", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages() - 2);
  EXPECT_EQ(view.stride(0), key.stride(0));
  fill_block_pattern(key, 0, 77);
  fill_block_pattern(view.select(0, 0), 0, 88);
  expect_block_pattern(key.select(0, 0), 0, 77);
  expect_block_pattern(key.select(0, 0), 1, 88);
}

TEST_F(VmmMLAKVCacheRegistryTest,
       LatentAndRopeBoundariesKeepIndependentMappings) {
  ASSERT_EQ(page_size_ % (kBlockSize * kLatentSize * sizeof(uint16_t)), 0);
  const int64_t blocks_per_key_page = static_cast<int64_t>(
      page_size_ / (kBlockSize * kLatentSize * sizeof(uint16_t)));
  ASSERT_GT(blocks_per_key_page, 1);
  const int64_t blocks_per_group = blocks_per_page();
  auto [keys, values] =
      create_mla_model("mla", 2 * blocks_per_group, /*num_layers=*/1);
  auto& pool = PhysicalPagePool::get_instance();
  const offset_t next_offset = static_cast<offset_t>(page_size_);
  const offset_t invalid_offset = static_cast<offset_t>(2 * page_size_);
  EXPECT_FALSE(registry_.map("mla", {0, invalid_offset}));
  EXPECT_EQ(pool.num_available(), pool_pages());
  ASSERT_TRUE(registry_.map("mla", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 0);
  ASSERT_TRUE(registry_.map("mla", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 0);

  const std::vector<int64_t> blocks = {0,
                                       blocks_per_key_page - 1,
                                       blocks_per_key_page,
                                       blocks_per_group - 1,
                                       blocks_per_group,
                                       2 * blocks_per_group - 1};
  for (size_t i = 0; i < blocks.size(); ++i) {
    fill_block_pattern(keys.front(), blocks[i], static_cast<uint8_t>(20 + i));
    fill_block_pattern(
        values.front(), blocks[i], static_cast<uint8_t>(100 + i));
  }
  EXPECT_FALSE(registry_.unmap("mla", {0, invalid_offset}));
  EXPECT_EQ(pool.num_available(), 0);
  for (size_t i = 0; i < blocks.size(); ++i) {
    expect_block_pattern(keys.front(), blocks[i], static_cast<uint8_t>(20 + i));
    expect_block_pattern(
        values.front(), blocks[i], static_cast<uint8_t>(100 + i));
  }
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "mla", /*layer_id=*/0, /*block_id=*/0, page_size_),
            std::make_pair(UINT64_MAX, UINT64_MAX));

  ASSERT_TRUE(registry_.unmap("mla", {0}));
  EXPECT_EQ(pool.num_available(), 9);
  expect_block_pattern(keys.front(), blocks_per_group, /*pattern=*/24);
  expect_block_pattern(values.front(), blocks_per_group, /*pattern=*/104);
  expect_block_pattern(keys.front(), 2 * blocks_per_group - 1, /*pattern=*/25);
  expect_block_pattern(
      values.front(), 2 * blocks_per_group - 1, /*pattern=*/105);
  ASSERT_TRUE(registry_.map("mla", {0}));
  EXPECT_EQ(pool.num_available(), 0);
  fill_block_pattern(keys.front(), /*block_id=*/0, /*pattern=*/50);
  fill_block_pattern(values.front(), /*block_id=*/0, /*pattern=*/150);
  expect_block_pattern(keys.front(), blocks_per_group, /*pattern=*/24);
  expect_block_pattern(values.front(), blocks_per_group, /*pattern=*/104);
}

TEST_F(VmmMLAKVCacheRegistryTest, TransferOffsetsUseIndependentRoleBlockSizes) {
  const int64_t blocks_per_group = blocks_per_page();
  auto [keys, values] =
      create_mla_model("mla", 2 * blocks_per_group, /*num_layers=*/1);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("mla", 0, 0).has_value());
  ASSERT_TRUE(registry_.map("mla", {0, static_cast<offset_t>(page_size_)}));
  auto& pool = PhysicalPagePool::get_instance();
  SharedPhysicalPageMapping mapping;
  mapping.init(device_, pool.get_all_pages(), page_size_);
  ASSERT_TRUE(mapping.is_initialized());
  const std::vector<int64_t> blocks{
      0, 1, blocks_per_group / 8, blocks_per_group - 1, blocks_per_group};
  for (int64_t block : blocks) {
    const uint8_t key_pattern = static_cast<uint8_t>(10 + block);
    const uint8_t value_pattern = static_cast<uint8_t>(30 + block);
    fill_block_pattern(keys.front(), block, key_pattern);
    fill_block_pattern(values.front(), block, value_pattern);
    const auto offsets =
        registry_.get_global_offsets_for_block("mla", 0, block);
    ASSERT_TRUE(offsets.has_value());
    EXPECT_FALSE(offsets->index_offset.has_value());
    EXPECT_EQ(offsets->k_offset % page_size_,
              block * kBlockSize * kLatentSize * sizeof(uint16_t) % page_size_);
    EXPECT_EQ(offsets->v_offset % page_size_,
              block * kBlockSize * kRopeSize * sizeof(uint16_t) % page_size_);
    expect_global_block_pattern(
        mapping, offsets->k_offset, keys.front(), key_pattern);
    expect_global_block_pattern(
        mapping, offsets->v_offset, values.front(), value_pattern);
  }
  EXPECT_FALSE(registry_.get_global_offsets_for_block("missing", 0, 0));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("mla", -1, 0));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("mla", 1, 0));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("mla", 0, -1));
  EXPECT_FALSE(
      registry_.get_global_offsets_for_block("mla", 0, 2 * blocks_per_group));
  ASSERT_TRUE(registry_.unmap("mla", {0}));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("mla", 0, 0));
  EXPECT_TRUE(
      registry_.get_global_offsets_for_block("mla", 0, blocks_per_group));
  ASSERT_TRUE(registry_.map("mla", {0}));
  fill_block_pattern(keys.front(), /*block_id=*/1, /*pattern=*/201);
  fill_block_pattern(values.front(), /*block_id=*/1, /*pattern=*/202);
  const auto remapped = registry_.get_global_offsets_for_block("mla", 0, 1);
  ASSERT_TRUE(remapped.has_value());
  expect_global_block_pattern(mapping, remapped->k_offset, keys.front(), 201);
  expect_global_block_pattern(mapping, remapped->v_offset, values.front(), 202);
}

TEST_F(VmmKVRegistryTest, CrossPageBlocksKeepSharedPagesUntilLastRelease) {
  const int64_t quarter = static_cast<int64_t>(page_size_ / 4);
  const auto keys = registry_.create_k_tensors(
      "model", {5, 3 * quarter}, torch::kUInt8, /*num_layers=*/1);
  const auto values = registry_.create_v_tensors(
      "model", {5, quarter}, torch::kUInt8, /*num_layers=*/1);
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(registry_.map_blocks("model", {}, {}));
  EXPECT_FALSE(registry_.map_blocks("model", {}, {1, -1}));
  EXPECT_FALSE(registry_.map_blocks("model", {}, {1, 5}));
  EXPECT_EQ(pool.num_available(), pool_pages());

  // K[1] straddles pages 0 and 1. V[0..3] all reside in page 0.
  ASSERT_TRUE(registry_.map_blocks("model", {}, {1, 1}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 3);
  fill_block_pattern(keys[0], 1, 41);
  ASSERT_TRUE(registry_.map_blocks("model", {}, {2, 0, 1, 2}));
  EXPECT_EQ(pool.num_available(), 0);
  fill_block_pattern(keys[0], 0, 33);
  fill_block_pattern(keys[0], 2, 55);
  fill_block_pattern(values[0], 2, 66);
  expect_block_pattern(keys[0], 1, 41);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("model", 0, 1));
  EXPECT_FALSE(registry_.unmap_blocks("model", {}, {2, 5}));
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {1, 1}));
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {1}));
  EXPECT_EQ(pool.num_available(), 0);
  expect_block_pattern(keys[0], 0, 33);
  expect_block_pattern(keys[0], 2, 55);
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {0}));
  EXPECT_EQ(pool.num_available(), 1);
  expect_block_pattern(values[0], 2, 66);
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {2}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, PinnedRangesSurviveModelUnmapAndConcurrentTrim) {
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(pool.reset());
  pool.init(device_, pool_pages(), page_size_, /*lazy=*/true);
  auto mapping = std::make_shared<SharedPhysicalPageMapping>();
  pool.attach_shared_mapping(mapping);
  const int64_t quarter = static_cast<int64_t>(page_size_ / 4);
  const auto keys = registry_.create_k_tensors(
      "model", {4, 3 * quarter}, torch::kUInt8, /*num_layers=*/1);
  const auto values = registry_.create_v_tensors(
      "model", {4, quarter}, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(registry_.map_blocks("model", {}, {1, 3}));
  fill_block_pattern(keys.front(), /*block_id=*/1, /*pattern=*/41);
  fill_block_pattern(values.front(), /*block_id=*/1, /*pattern=*/42);

  // The first block shares mapped pages with block 1 but was never admitted.
  EXPECT_FALSE(registry_.pin_blocks("model", {1, 0}));
  auto source = registry_.pin_blocks("model", {1, 1});
  auto destination = registry_.pin_blocks("model", {1});
  ASSERT_TRUE(source);
  ASSERT_TRUE(destination);
  ASSERT_EQ(source->layers.size(), 1u);
  ASSERT_EQ(source->layers.front().size(), 2u);
  const auto& block = source->layers.front().front();
  ASSERT_EQ(block.key.size(), 2u);
  ASSERT_EQ(block.value.size(), 1u);
  EXPECT_TRUE(block.index.empty());
  EXPECT_EQ(block.key[0].offset % page_size_, 3 * quarter);
  EXPECT_EQ(block.key[0].bytes, quarter);
  EXPECT_EQ(block.key[1].offset % page_size_, 0u);
  EXPECT_EQ(block.key[1].bytes, 2 * quarter);
  EXPECT_EQ(block.value[0].offset % page_size_, quarter);
  EXPECT_EQ(block.value[0].bytes, quarter);

  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {1, 3}));
  EXPECT_FALSE(registry_.pin_blocks("model", {1}));
  EXPECT_FALSE(pool.detach_shared_mapping(mapping.get()));
  size_t trimmed = 0;
  std::thread trim([&] {
    CHECK_EQ(aclrtSetDevice(/*device_id=*/0), ACL_SUCCESS);
    trimmed = pool.trim_idle();
  });
  destination.reset();
  trim.join();
  EXPECT_EQ(trimmed, 1u);
  EXPECT_EQ(pool.num_available(), 1u);
  EXPECT_TRUE(pool.batch_get(2).empty());
  for (const auto& part : block.key) {
    const auto* ptr =
        static_cast<const uint8_t*>(mapping->base_vaddr()) + part.offset;
    std::vector<uint8_t> actual(part.bytes);
    ASSERT_EQ(aclrtMemcpy(actual.data(),
                          actual.size(),
                          ptr,
                          part.bytes,
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_SUCCESS);
    EXPECT_EQ(actual, std::vector<uint8_t>(part.bytes, 41));
  }
  expect_global_block_pattern(
      *mapping, block.value.front().offset, values.front(), 42);
  source.reset();
  EXPECT_EQ(pool.trim_idle(), 3u);
  EXPECT_EQ(pool.num_committed(), 0u);
  EXPECT_TRUE(pool.detach_shared_mapping(mapping.get()));
}

TEST_F(VmmIndexedKVCacheRegistryTest, PinRejectsHolesAndPreservesIndexOwners) {
  auto& pool = PhysicalPagePool::get_instance();
  auto mapping = std::make_shared<SharedPhysicalPageMapping>();
  pool.attach_shared_mapping(mapping);
  const int64_t count = blocks_per_page();
  auto [keys, values, indices] = create_indexed_model(
      "indexed", 2 * count, /*num_layers=*/2, {false, true});
  ASSERT_TRUE(registry_.map("indexed", {0}));
  EXPECT_FALSE(
      registry_.pin_blocks("indexed", {0, static_cast<uint64_t>(count)}));
  auto pinned = registry_.pin_blocks("indexed", {1, 0});
  ASSERT_TRUE(pinned);
  ASSERT_EQ(pinned->layers.size(), 2u);
  EXPECT_TRUE(pinned->layers[0][0].index.empty());
  const auto& index = pinned->layers[1][0].index;
  ASSERT_EQ(index.size(), 1u);
  fill_block_pattern(indices[1], /*block_id=*/1, /*pattern=*/73);
  expect_global_block_pattern(*mapping, index.front().offset, indices[1], 73);
  pinned.reset();
  ASSERT_TRUE(registry_.unmap("indexed", {0}));
  EXPECT_EQ(pool.num_available(), pool_pages());
  EXPECT_TRUE(pool.detach_shared_mapping(mapping.get()));
}

TEST_F(VmmKVRegistryTest, SparseKeyOnlyBlocksLeaveGapsUnmapped) {
  const VmmKVPartition history{CacheNamespace::MAIN, 2};
  const auto keys =
      registry_.create_tensors("model",
                               history,
                               Role::KEY,
                               {8, static_cast<int64_t>(page_size_)},
                               torch::kUInt8,
                               /*num_layers=*/1,
                               /*layer_owned=*/{});
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(registry_.map_blocks("model", history, {7, 2, 1}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 3);
  fill_block_pattern(keys[0], 7, 17);
  ASSERT_TRUE(registry_.map_blocks("model", history, {4}));
  EXPECT_EQ(pool.num_available(), 0);
  ASSERT_TRUE(registry_.unmap_blocks("model", history, {1, 2, 4}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 1);
  expect_block_pattern(keys[0], 7, 17);
  ASSERT_TRUE(registry_.unmap_blocks("model", history, {7}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, BlockMappingShortageDoesNotPublishReferences) {
  const int64_t page = static_cast<int64_t>(page_size_);
  const auto keys = registry_.create_k_tensors(
      "model", {3, page + page / 2}, torch::kUInt8, /*num_layers=*/1);
  const auto values = registry_.create_v_tensors(
      "model", {3, 1}, torch::kUInt8, /*num_layers=*/1);
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(registry_.map_blocks("model", {}, {0}));
  ASSERT_EQ(pool.num_available(), 1);
  fill_block_pattern(keys[0], 0, 22);
  fill_block_pattern(values[0], 0, 77);
  EXPECT_FALSE(registry_.map_blocks("model", {}, {1, 2}));
  EXPECT_EQ(pool.num_available(), 1);
  expect_block_pattern(keys[0], 0, 22);
  expect_block_pattern(values[0], 0, 77);
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {0}));
  EXPECT_EQ(pool.num_available(), pool_pages());
  ASSERT_TRUE(registry_.map_blocks("model", {}, {2}));
  fill_block_pattern(keys[0], 2, 99);
  expect_block_pattern(keys[0], 2, 99);
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {2}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, TransferOnlyExposesLiveBlocksOnSharedPages) {
  const int64_t width = static_cast<int64_t>(page_size_ / 4);
  registry_.create_k_tensors("model", {4, width}, torch::kUInt8, 1);
  registry_.create_v_tensors("model", {4, width}, torch::kUInt8, 1);
  ASSERT_TRUE(registry_.map_blocks("model", {}, {0, 2}));
  const auto before = registry_.get_global_offsets_for_block("model", 0, 2);
  ASSERT_TRUE(before);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("model", 0, 1));
  EXPECT_FALSE(registry_.can_prepare_mapping("model", {0}));
  EXPECT_FALSE(registry_.unmap("model", {0}));
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {0}));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("model", 0, 0));
  EXPECT_EQ(registry_.get_global_offsets_for_block("model", 0, 0, width),
            std::make_pair(UINT64_MAX, UINT64_MAX));
  EXPECT_EQ(registry_.get_global_offsets_for_block("model", 0, 2, width),
            std::make_pair(before->k_offset, before->v_offset));
  ASSERT_TRUE(registry_.unmap_blocks("model", {}, {2}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, BatchCountsSharedPagesOnceAcrossRepeatedPartitions) {
  const VmmKVPartition main{CacheNamespace::MAIN, 0};
  const VmmKVPartition draft{CacheNamespace::SPEC_DRAFT, 0};
  const auto main_keys = create_shared_page_partition(main);
  const auto draft_keys = create_shared_page_partition(draft);
  auto& pool = PhysicalPagePool::get_instance();
  const VmmKVBlocks blocks{{main, {1, 1}}, {draft, {0}}, {main, {0, 1}}};
  EXPECT_EQ(registry_.count_missing_pages("model", blocks), 4U);
  EXPECT_EQ(pool.num_available(), pool_pages());
  ASSERT_TRUE(registry_.map_block_batch("model", blocks, /*expected_pages=*/4));
  ASSERT_EQ(pool.num_available(), 0);
  fill_block_pattern(main_keys, /*block_id=*/1, /*pattern=*/39);
  fill_block_pattern(draft_keys, /*block_id=*/0, /*pattern=*/81);

  // Both draft pages already exist. Block 1 still acquires its own reference.
  const VmmKVBlocks shared{{draft, {1}}};
  EXPECT_EQ(registry_.count_missing_pages("model", shared), 0U);
  ASSERT_TRUE(registry_.map_block_batch("model", shared, /*expected_pages=*/0));
  EXPECT_TRUE(registry_.get_global_offsets_for_block("model", 0, 1, draft));
  EXPECT_EQ(registry_.unmap_block_batch("model", {{main, {0}}, {draft, {1}}}),
            0U);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("model", 0, 1, draft));
  ASSERT_FALSE(
      registry_.unmap_block_batch("model", {{main, {1}}, {draft, {1}}}));
  ASSERT_TRUE(registry_.get_global_offsets_for_block("model", 0, 1, main));
  expect_block_pattern(main_keys, /*block_id=*/1, /*pattern=*/39);
  expect_block_pattern(draft_keys, /*block_id=*/0, /*pattern=*/81);
  EXPECT_EQ(
      registry_.unmap_block_batch("model", {{main, {1}}, {draft, {0, 0}}}), 4U);
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, BatchRejectsInvalidOrStaleEntriesBeforeMapping) {
  const VmmKVPartition first{CacheNamespace::MAIN, 0};
  const VmmKVPartition second{CacheNamespace::MAIN, 1};
  create_shared_page_partition(first);
  create_shared_page_partition(second);
  const VmmKVBlocks request{{first, {0}}, {second, {1}}};
  EXPECT_EQ(registry_.count_missing_pages("model", request), 4U);
  ASSERT_TRUE(registry_.map_blocks("model", second, {0}));
  EXPECT_FALSE(
      registry_.map_block_batch("model", request, /*expected_pages=*/4));
  const VmmKVBlocks invalid{{first, {0}}, {second, {4}}};
  EXPECT_FALSE(registry_.count_missing_pages("model", invalid));
  EXPECT_FALSE(
      registry_.map_block_batch("model", invalid, /*expected_pages=*/2));
  const VmmKVBlocks overlap{{first, {0}}, {second, {0, 1}}};
  EXPECT_FALSE(registry_.count_missing_pages("model", overlap));
  EXPECT_FALSE(
      registry_.map_block_batch("model", overlap, /*expected_pages=*/2));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 2U);
  EXPECT_EQ(registry_.count_missing_pages("model", request), 2U);
  ASSERT_TRUE(
      registry_.map_block_batch("model", request, /*expected_pages=*/2));
  EXPECT_EQ(registry_.unmap_block_batch("model", request), 2U);
  EXPECT_TRUE(registry_.get_global_offsets_for_block("model", 0, 0, second));
}

TEST_F(VmmKVRegistryTest, BatchShortagePreservesExistingMappingsAndReferences) {
  const VmmKVPartition first{CacheNamespace::MAIN, 0};
  const VmmKVPartition second{CacheNamespace::MAIN, 1};
  const auto keys = create_shared_page_partition(first);
  create_shared_page_partition(second);
  ASSERT_TRUE(registry_.map_blocks("model", first, {0}));
  const auto before =
      registry_.get_global_offsets_for_block("model", 0, 0, first);
  ASSERT_TRUE(before);
  fill_block_pattern(keys, /*block_id=*/0, /*pattern=*/57);
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_EQ(pool.num_available(), 2U);

  // The first partition fits on its own. The second needs two more pages.
  const VmmKVBlocks blocks{{first, {1, 2}}, {second, {0}}};
  EXPECT_EQ(registry_.count_missing_pages("model", blocks), 4U);
  EXPECT_FALSE(
      registry_.map_block_batch("model", blocks, /*expected_pages=*/4));
  EXPECT_EQ(pool.num_available(), 2U);
  EXPECT_EQ(registry_.count_missing_pages("model", blocks), 4U);
  EXPECT_FALSE(registry_.get_global_offsets_for_block("model", 0, 1, first));
  const auto after =
      registry_.get_global_offsets_for_block("model", 0, 0, first);
  ASSERT_TRUE(after);
  EXPECT_EQ(before->k_offset, after->k_offset);
  EXPECT_EQ(before->v_offset, after->v_offset);
  expect_block_pattern(keys, /*block_id=*/0, /*pattern=*/57);
  ASSERT_TRUE(registry_.unmap_blocks("model", first, {0}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

class VmmCompressedKVCacheRegistryTest : public VmmKVRegistryTest {
 protected:
  size_t pool_pages() const override { return 150; }
};

TEST_F(VmmCompressedKVCacheRegistryTest, DeepSeekV4ProMapsOnlyTouchedC4Pages) {
  ASSERT_EQ(page_size_, 2U * 1024 * 1024);
  std::vector<int32_t> ratios(61, 128);
  for (size_t layer = 2; layer < ratios.size(); layer += 2) {
    ratios[layer] = 4;
  }
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(61)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios(std::move(ratios));
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  const auto& tables = layout->cache_tables();
  const auto& slot = tables.slots().at(tables.history_slot(4));
  const VmmKVPartition c4{CacheNamespace::MAIN, slot.partition_id.ordinal};
  constexpr int64_t kBlocks = 160;
  KVCacheCapacity capacity;
  capacity.swa_count(3).c4_count(kBlocks).c128_count(5);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  auto allocator = create_vmm_kv_tensor_allocator(
      registry_, "pro", CacheNamespace::MAIN, allocation);
  allocator->begin_layer(2);
  auto scale = allocator->allocate(
      Role::INDEX_SCALE, {kBlocks, kBlockSize, 1}, torch::kFloat16, device_);
  // At 2 MiB per page the three tensors cover 16, 128 and 8192 blocks.
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(registry_.map_blocks("pro", c4, {0}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 90);
  ASSERT_TRUE(registry_.map_blocks("pro", c4, {1, 15}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 90);
  ASSERT_TRUE(registry_.map_blocks("pro", c4, {16}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 120);
  fill_block_pattern(scale, 16, 51);
  ASSERT_TRUE(registry_.unmap_blocks("pro", c4, {0, 15, 1}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 90);
  ASSERT_TRUE(registry_.map_blocks("pro", c4, {128}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 150);
  fill_block_pattern(scale, 128, 99);
  expect_block_pattern(scale, 16, 51);
  ASSERT_TRUE(registry_.unmap_blocks("pro", c4, {16}));
  expect_block_pattern(scale, 128, 99);
  ASSERT_TRUE(registry_.unmap_blocks("pro", c4, {128}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmCompressedKVCacheRegistryTest,
       DeepSeekV41FlashMapsOnlySourceHistory) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  const auto args = test::deepseek_v41_flash_args();
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  options.indexer_cache_dtype = "int8";
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.swa_count(3).c1_count(130).c2_count(65);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  KVCacheCreateOptions storage(*layout);
  storage.device(device_)
      .model_id("flash")
      .enable_vmm_kvcache(true)
      .tensor_allocator(create_vmm_kv_tensor_allocator(
          registry_, "flash", CacheNamespace::MAIN, allocation));
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, allocation.shape, storage);

  // Only compressor layers write INDEX. Reindexers compute new top-k
  // from the shared history and candidates produced by layer 20.
  ASSERT_EQ(caches.size(), 40u);
  for (int32_t id = 0; id < args.n_layers(); ++id) {
    SCOPED_TRACE(id);
    const auto& cache = caches[id];
    const bool c2 = id == 2 || id == 8 || id == 14;
    const bool owner = c2 || id == 20;
    EXPECT_TRUE(cache.get_swa_cache().defined());
    EXPECT_EQ(cache.get_compress_kv_state().defined(), c2);
    EXPECT_EQ(cache.get_compress_score_state().defined(), c2);
    EXPECT_EQ(cache.get_k_cache().defined(), owner);
    EXPECT_EQ(cache.get_index_cache().defined(), owner);
    ASSERT_EQ(cache.get_indexer_cache_scale().has_value(), owner);
  }
  for (const int32_t id : args.index_source_layer_ids()) {
    SCOPED_TRACE(id);
    const auto& layer = layout->layer(id);
    EXPECT_EQ(layer.topk_source, id);
    if (id > args.candidate_source_layer_id()) {
      EXPECT_TRUE(layer.reindex);
      EXPECT_EQ(layer.kv_source, args.candidate_source_layer_id());
    }
  }

  const auto& tables = layout->cache_tables();
  const auto partition = [&](int32_t ratio) {
    const auto& slot = tables.slots().at(tables.history_slot(ratio));
    return VmmKVPartition{CacheNamespace::MAIN, slot.partition_id.ordinal};
  };
  const auto c1 = partition(1);
  const auto c2 = partition(2);
  const VmmKVPartition encoder{CacheNamespace::MAIN,
                               tables.slots().front().partition_id.ordinal};
  ASSERT_NE(tables.decoder_window(), nullptr);
  const VmmKVPartition decoder{CacheNamespace::MAIN,
                               tables.decoder_window()->partition_id.ordinal};
  const auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), pool_pages());
  // The encoder owns twenty windows plus three pairs of C2 accumulators.
  // Decoder layers start at the C1 source and have independent block IDs.
  ASSERT_TRUE(registry_.map_blocks("flash", encoder, {1}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 26u);
  ASSERT_TRUE(registry_.map_blocks("flash", decoder, {2}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 46u);
  const size_t history_budget = pool.num_available();
  fill_block_pattern(
      caches[20].get_swa_cache(), /*block_id=*/2, /*pattern=*/11);
  fill_block_pattern(
      caches[19].get_swa_cache(), /*block_id=*/1, /*pattern=*/12);
  fill_block_pattern(
      caches[8].get_compress_kv_state(), /*block_id=*/1, /*pattern=*/13);
  // A sparse write touches one KEY, one INT8 INDEX and one FP16 SCALE
  // page per owner, even though the two partitions share block numbers.
  ASSERT_TRUE(registry_.map_blocks("flash", c2, {1}));
  EXPECT_EQ(history_budget - pool.num_available(), 9u);
  ASSERT_TRUE(registry_.map_blocks("flash", c1, {1}));
  EXPECT_EQ(history_budget - pool.num_available(), 12u);
  const auto& source = caches[args.candidate_source_layer_id()];
  const auto scale = source.get_indexer_cache_scale();
  ASSERT_TRUE(scale);
  EXPECT_EQ(scale->scalar_type(), torch::kFloat16);
  EXPECT_EQ(source.get_index_cache().scalar_type(), torch::kInt8);
  fill_block_pattern(source.get_index_cache(), /*block_id=*/1, /*pattern=*/17);
  fill_block_pattern(*scale, /*block_id=*/1, /*pattern=*/19);
  // C1 ID 128 needs new KEY and INDEX pages but shares the SCALE page.
  ASSERT_TRUE(registry_.map_blocks("flash", c1, {128}));
  EXPECT_EQ(history_budget - pool.num_available(), 14u);
  fill_block_pattern(*scale, /*block_id=*/128, /*pattern=*/23);
  ASSERT_TRUE(registry_.unmap_blocks("flash", c2, {1}));
  expect_block_pattern(
      source.get_index_cache(), /*block_id=*/1, /*pattern=*/17);
  expect_block_pattern(*scale, /*block_id=*/1, /*pattern=*/19);
  ASSERT_TRUE(registry_.unmap_blocks("flash", c1, {1}));
  EXPECT_EQ(history_budget - pool.num_available(), 3u);
  expect_block_pattern(*scale, /*block_id=*/128, /*pattern=*/23);
  ASSERT_TRUE(registry_.unmap_blocks("flash", c1, {128}));
  EXPECT_EQ(pool.num_available(), history_budget);
  expect_block_pattern(
      caches[19].get_swa_cache(), /*block_id=*/1, /*pattern=*/12);
  expect_block_pattern(
      caches[8].get_compress_kv_state(), /*block_id=*/1, /*pattern=*/13);
  ASSERT_TRUE(registry_.unmap_blocks("flash", encoder, {1}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 20u);
  expect_block_pattern(
      caches[20].get_swa_cache(), /*block_id=*/2, /*pattern=*/11);
  ASSERT_TRUE(registry_.unmap_blocks("flash", decoder, {2}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmCompressedKVCacheRegistryTest,
       DeepSeekV41PinsOnlyExportedTensorOwners) {
  auto args = test::deepseek_v41_flash_args();
  args.enable_swa_bounded_replay(false);
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  options.indexer_cache_dtype = "int8";
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.swa_count(3).c1_count(4).c2_count(2);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  KVCacheCreateOptions storage(*layout);
  storage.device(device_)
      .model_id("flash")
      .enable_vmm_kvcache(true)
      .tensor_allocator(create_vmm_kv_tensor_allocator(
          registry_, "flash", CacheNamespace::MAIN, allocation));
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, allocation.shape, storage);

  auto& pool = PhysicalPagePool::get_instance();
  auto mapping = std::make_shared<SharedPhysicalPageMapping>();
  pool.attach_shared_mapping(mapping);
  const VmmKVPartition window{CacheNamespace::MAIN, 0};
  const VmmKVPartition c1{CacheNamespace::MAIN, 1};
  const VmmKVPartition c2{CacheNamespace::MAIN, 2};
  ASSERT_TRUE(registry_.map_blocks("flash", window, {2}));
  ASSERT_TRUE(registry_.map_blocks("flash", c1, {1, 3}));
  ASSERT_TRUE(registry_.map_blocks("flash", c2, {1}));
  const size_t available = pool.num_available();

  // A logical hole can share backing with a live neighbor. An invalid last
  // group must not leave pages from the preceding groups pinned.
  std::vector<KVTransferMapping> mappings{
      {cache_group_id(BlockType::C2), {1}, {}},
      {cache_group_id(BlockType::SWA), {2}, {}},
      {cache_group_id(BlockType::C1), {3, 0}, {}}};
  EXPECT_FALSE(registry_.pin_partitions("flash", mappings));
  mappings.back().local_ids = {3, 1};
  auto pinned = registry_.pin_partitions("flash", mappings);
  ASSERT_TRUE(pinned);

  // Compare the VMM transfer plan against the actual worker tensor exports,
  // including C2 compressor state, quantized scales and non-owning layers.
  size_t exported = 0;
  for (int64_t layer = 0; layer < args.n_layers(); ++layer) {
    SCOPED_TRACE(layer);
    for (const auto& item : caches.at(layer).get_cache_tensors()) {
      ++exported;
      const auto tensor = std::ranges::find_if(
          pinned->tensors, [&](const PinnedKVTensor& candidate) {
            return candidate.layer_id == layer &&
                   candidate.group_id == item.group_id &&
                   candidate.role == static_cast<int32_t>(item.role);
          });
      ASSERT_NE(tensor, pinned->tensors.end());
      const auto group = std::ranges::find(
          mappings, item.group_id, &KVTransferMapping::group_id);
      ASSERT_NE(group, mappings.end());
      ASSERT_EQ(tensor->blocks.size(), group->local_ids.size());
      const size_t bytes = item.tensor.stride(0) * item.tensor.element_size();
      for (size_t i = 0; i < tensor->blocks.size(); ++i) {
        const auto& ranges = tensor->blocks[i];
        ASSERT_EQ(ranges.size(), 1u);
        EXPECT_EQ(ranges.front().bytes, bytes);
        EXPECT_EQ(ranges.front().offset % page_size_,
                  group->local_ids[i] * bytes % page_size_);
      }
    }
  }
  EXPECT_EQ(pinned->tensors.size(), exported);
  ASSERT_TRUE(registry_.unmap_blocks("flash", c2, {1}));
  ASSERT_TRUE(registry_.unmap_blocks("flash", c1, {1, 3}));
  ASSERT_TRUE(registry_.unmap_blocks("flash", window, {2}));
  EXPECT_EQ(pool.num_available(), available);
  pinned.reset();
  EXPECT_EQ(pool.num_available(), pool_pages());
  EXPECT_TRUE(pool.detach_shared_mapping(mapping.get()));
}

TEST_F(VmmKVRegistryTest, DeepSeekV41C2OnlyUsesSecondHistoryCount) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(1)
      .head_dim(kLatentSize)
      .index_head_dim(kIndexSize)
      .sliding_window(kBlockSize)
      .compress_ratios({2})
      .kv_source_layer_ids({0});
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.swa_count(2).c2_count(5);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  auto allocator = create_vmm_kv_tensor_allocator(
      registry_, "c2", CacheNamespace::MAIN, allocation);
  // C2 moves to table slot one, but the wire shape remains [SWA, 0, C2].
  const VmmKVPartition c2{CacheNamespace::MAIN, 1};
  auto& pool = PhysicalPagePool::get_instance();
  auto mapping = std::make_shared<SharedPhysicalPageMapping>();
  pool.attach_shared_mapping(mapping);
  ASSERT_TRUE(registry_.map_blocks("c2", c2, {4}));
  allocator->begin_layer(0);
  const auto keys = allocator->allocate(
      Role::KEY, {5, kBlockSize, 1, kLatentSize}, torch::kBFloat16, device_);
  fill_block_pattern(keys, /*block_id=*/4, /*pattern=*/37);
  expect_block_pattern(keys, /*block_id=*/4, /*pattern=*/37);
  EXPECT_FALSE(registry_.pin_partitions(
      "c2", {{cache_group_id(BlockType::C1), {4}, {}}}));
  auto pinned =
      registry_.pin_partitions("c2",
                               {{cache_group_id(BlockType::SWA), {}, {}},
                                {cache_group_id(BlockType::C2), {4}, {}}});
  ASSERT_TRUE(pinned);
  const auto key = std::ranges::find(
      pinned->tensors, static_cast<int32_t>(Role::KEY), &PinnedKVTensor::role);
  ASSERT_NE(key, pinned->tensors.end());
  ASSERT_EQ(key->blocks.size(), 1u);
  ASSERT_EQ(key->blocks.front().size(), 1u);
  EXPECT_EQ(key->group_id, cache_group_id(BlockType::C2));
  ASSERT_TRUE(registry_.unmap_blocks("c2", c2, {4}));
  expect_global_block_pattern(
      *mapping, key->blocks.front().front().offset, keys, /*pattern=*/37);
  pinned.reset();
  EXPECT_TRUE(pool.detach_shared_mapping(mapping.get()));
}

class VmmWindowKVCacheRegistryTest : public VmmKVRegistryTest {
 protected:
  size_t pool_pages() const override { return 13; }
};

TEST_F(VmmWindowKVCacheRegistryTest,
       DeepSeekV4GraphReplaysAcrossHistoryPartitions) {
  ASSERT_EQ(page_size_, 2U * 1024 * 1024);
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(kLatentSize)
      .index_head_dim(kIndexSize)
      .sliding_window(kBlockSize)
      .compress_ratios({1, 128, 4});
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.swa_count(3).c4_count(64).c128_count(2);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  KVCacheCreateOptions storage(*layout);
  storage.device(device_)
      .model_id("v4")
      .enable_vmm_kvcache(true)
      .tensor_allocator(create_vmm_kv_tensor_allocator(
          registry_, "v4", CacheNamespace::MAIN, allocation));
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, allocation.shape, storage);
  const auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), pool_pages());
  const auto& tables = layout->cache_tables();
  const VmmKVPartition swa{CacheNamespace::MAIN,
                           tables.slots().front().partition_id.ordinal};
  ASSERT_TRUE(registry_.map_blocks("v4", swa, {1}));
  EXPECT_EQ(pool.num_available(), 4u);
  const auto window = caches[2].get_swa_cache();
  const auto state = caches[1].get_compress_kv_state();
  fill_block_pattern(window, /*block_id=*/1, /*pattern=*/17);
  fill_block_pattern(state, /*block_id=*/1, /*pattern=*/33);

  const auto partition = [&](int32_t ratio) {
    const auto& slot = tables.slots().at(tables.history_slot(ratio));
    return VmmKVPartition{CacheNamespace::MAIN, slot.partition_id.ordinal};
  };
  const auto c4 = partition(4);
  const auto c128 = partition(128);
  ASSERT_TRUE(registry_.map_blocks("v4", c4, {1}));
  EXPECT_EQ(pool.num_available(), 1u);
  ASSERT_TRUE(registry_.map_blocks("v4", c128, {1}));
  EXPECT_EQ(pool.num_available(), 0u);
  const auto source = caches[2].get_k_cache()[1];
  const auto destination = caches[1].get_k_cache()[1];
  const auto index = caches[2].get_index_cache();
  const auto scale = caches[2].get_indexer_cache_scale();
  ASSERT_TRUE(scale);
  fill_block_pattern(index, /*block_id=*/1, /*pattern=*/51);
  fill_block_pattern(*scale, /*block_id=*/1, /*pattern=*/67);

  const auto stream =
      c10_npu::getStreamFromPool(/*isHighPriority=*/false, device_.index());
  c10_npu::NPUStreamGuard stream_guard(stream);
  c10_npu::NPUGraph graph;
  ASSERT_NO_FATAL_FAILURE(
      capture_copy(graph, stream.stream(), source, destination));
  const auto replay = [&](uint8_t pattern) {
    fill_block_pattern(caches[2].get_k_cache(), /*block_id=*/1, pattern);
    fill_block_pattern(caches[1].get_k_cache(), /*block_id=*/1, /*pattern=*/0);
    graph.replay();
    ASSERT_EQ(aclrtSynchronizeStream(stream.stream()), ACL_SUCCESS);
    expect_block_pattern(caches[1].get_k_cache(), /*block_id=*/1, pattern);
  };
  replay(11);

  // With a full pool the next C4 key takes C128's page. Rebinding C128
  // then takes the original C4 key page while INDEX and SCALE stay shared.
  const int32_t next = static_cast<int32_t>(page_size_ / source.nbytes());
  ASSERT_TRUE(registry_.unmap_blocks("v4", c128, {1}));
  expect_block_pattern(index, /*block_id=*/1, /*pattern=*/51);
  expect_block_pattern(*scale, /*block_id=*/1, /*pattern=*/67);
  ASSERT_TRUE(registry_.map_blocks("v4", c4, {next}));
  ASSERT_TRUE(registry_.unmap_blocks("v4", c4, {1}));
  ASSERT_TRUE(registry_.map_blocks("v4", c128, {1}));
  ASSERT_TRUE(registry_.unmap_blocks("v4", c4, {next}));
  ASSERT_TRUE(registry_.map_blocks("v4", c4, {1}));
  replay(22);

  ASSERT_TRUE(registry_.unmap_blocks("v4", c4, {1}));
  expect_block_pattern(caches[1].get_k_cache(), /*block_id=*/1, /*pattern=*/22);
  ASSERT_TRUE(registry_.unmap_blocks("v4", c128, {1}));
  EXPECT_EQ(pool.num_available(), 4u);
  expect_block_pattern(window, /*block_id=*/1, /*pattern=*/17);
  expect_block_pattern(state, /*block_id=*/1, /*pattern=*/33);
  ASSERT_TRUE(registry_.unmap_blocks("v4", swa, {1}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmWindowKVCacheRegistryTest, WindowAndCompressorShareBlockLifetime) {
  ASSERT_EQ(page_size_, 2U * 1024 * 1024);
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(2)
      .head_dim(kLatentSize)
      .index_head_dim(kIndexSize)
      .sliding_window(kBlockSize)
      .compress_ratios({4, 128});
  CacheLayoutOptions options;
  options.block_size = kBlockSize;
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.swa_count(9).c4_count(64).c128_count(2);
  const KVCacheAllocation allocation{KVCacheShape(capacity, *layout), layout};
  KVCacheCreateOptions storage(*layout);
  storage.device(device_)
      .model_id("v4")
      .enable_vmm_kvcache(true)
      .tensor_allocator(create_vmm_kv_tensor_allocator(
          registry_, "v4", CacheNamespace::MAIN, allocation));
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, allocation.shape, storage);
  const VmmKVPartition window{
      CacheNamespace::MAIN,
      layout->cache_tables().slots().front().partition_id.ordinal};
  const auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(registry_.map_blocks("v4", window, {1, 2}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 8u);
  const std::vector<torch::Tensor> tensors{
      caches[0].get_swa_cache(),
      caches[0].get_compress_kv_state(),
      caches[0].get_compress_score_state(),
      caches[0].get_compress_index_kv_state(),
      caches[0].get_compress_index_score_state(),
      caches[1].get_swa_cache(),
      caches[1].get_compress_kv_state(),
      caches[1].get_compress_score_state()};
  for (size_t i = 0; i < tensors.size(); ++i) {
    fill_block_pattern(tensors[i], 2, static_cast<uint8_t>(i + 1));
  }

  // Block four crosses the C4 boundary. Block eight also needs two new
  // C128 pages. A failed reservation must not acquire even shared references.
  ASSERT_TRUE(registry_.map_blocks("v4", window, {4}));
  EXPECT_EQ(pool.num_available(), 3u);
  const VmmKVBlocks next{{window, {8}}};
  EXPECT_EQ(registry_.count_missing_pages("v4", next), 4u);
  EXPECT_FALSE(registry_.map_block_batch("v4", next, /*expected_pages=*/4));
  EXPECT_EQ(registry_.count_missing_pages("v4", next), 4u);
  ASSERT_TRUE(registry_.unmap_blocks("v4", window, {1, 4}));
  EXPECT_EQ(pool.num_available(), 5u);
  ASSERT_TRUE(registry_.map_block_batch("v4", next, /*expected_pages=*/4));
  for (size_t i = 0; i < tensors.size(); ++i) {
    fill_block_pattern(tensors[i], 8, static_cast<uint8_t>(i + 20));
    expect_block_pattern(tensors[i], 2, static_cast<uint8_t>(i + 1));
  }
  ASSERT_TRUE(registry_.unmap_blocks("v4", window, {2}));
  EXPECT_EQ(pool_pages() - pool.num_available(), 8u);
  for (size_t i = 0; i < tensors.size(); ++i) {
    expect_block_pattern(tensors[i], 8, static_cast<uint8_t>(i + 20));
  }
  ASSERT_TRUE(registry_.unmap_blocks("v4", window, {8}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest, TransferRejectsBlocksThatDoNotDivideOnePage) {
  registry_.create_k_tensors("large_block",
                             {1, static_cast<int64_t>(2 * page_size_)},
                             torch::kUInt8,
                             /*num_layers=*/1);
  registry_.create_v_tensors("large_block",
                             {1, static_cast<int64_t>(page_size_)},
                             torch::kUInt8,
                             /*num_layers=*/1);
  ASSERT_TRUE(registry_.map("large_block", {0}));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("large_block", 0, 0));
  registry_.erase("large_block");

  ASSERT_NE(page_size_ % 3, 0U);
  registry_.create_k_tensors("misaligned",
                             {static_cast<int64_t>(page_size_), 3},
                             torch::kUInt8,
                             /*num_layers=*/1);
  registry_.create_v_tensors("misaligned",
                             {static_cast<int64_t>(page_size_), 1},
                             torch::kUInt8,
                             /*num_layers=*/1);
  ASSERT_TRUE(registry_.map("misaligned", {0}));
  EXPECT_FALSE(registry_.get_global_offsets_for_block("misaligned", 0, 0));
}

TEST_F(VmmMLAKVCacheRegistryTest,
       ShortageDoesNotPartiallyMapLatentRopeOrAnotherLayer) {
  create_model("busy", /*num_layers=*/1);
  auto [keys, values] =
      create_mla_model("mla", blocks_per_page(), /*num_layers=*/2);
  ASSERT_TRUE(registry_.map("busy", {0}));
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_EQ(pool.num_available(), 16);
  const auto busy_offsets = registry_.get_global_offsets_for_block(
      "busy", /*layer_id=*/0, /*block_id=*/0, page_size_);

  EXPECT_FALSE(registry_.map("mla", {0}));
  EXPECT_EQ(pool.num_available(), 16);
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "busy", /*layer_id=*/0, /*block_id=*/0, page_size_),
            busy_offsets);
  ASSERT_TRUE(registry_.unmap("mla", {0}));
  EXPECT_EQ(pool.num_available(), 16);
  ASSERT_TRUE(registry_.unmap("busy", {0}));
  ASSERT_TRUE(registry_.map("mla", {0}));
  EXPECT_EQ(pool.num_available(), 0);
  for (size_t layer = 0; layer < keys.size(); ++layer) {
    fill_block_pattern(
        keys[layer], blocks_per_page() - 1, static_cast<uint8_t>(30 + layer));
    fill_block_pattern(values[layer],
                       blocks_per_page() - 1,
                       static_cast<uint8_t>(130 + layer));
  }
  for (size_t layer = 0; layer < keys.size(); ++layer) {
    expect_block_pattern(
        keys[layer], blocks_per_page() - 1, static_cast<uint8_t>(30 + layer));
    expect_block_pattern(values[layer],
                         blocks_per_page() - 1,
                         static_cast<uint8_t>(130 + layer));
  }
}

TEST_F(VmmMLAKVCacheRegistryTest,
       IncompleteLogicalPagesDoNotChangeExistingMappings) {
  ASSERT_GT(blocks_per_page(), 1);
  auto [keys, values] =
      create_mla_model("mla", 2 * blocks_per_page() - 1, /*num_layers=*/1);
  auto& pool = PhysicalPagePool::get_instance();
  const offset_t partial_offset = static_cast<offset_t>(page_size_);
  EXPECT_FALSE(registry_.map("mla", {0, partial_offset}));
  EXPECT_EQ(pool.num_available(), pool_pages());
  ASSERT_TRUE(registry_.map("mla", {0}));
  fill_block_pattern(keys.front(), /*block_id=*/0, /*pattern=*/51);
  fill_block_pattern(values.front(), /*block_id=*/0, /*pattern=*/151);
  EXPECT_FALSE(registry_.map("mla", {partial_offset}));
  EXPECT_FALSE(registry_.unmap("mla", {0, partial_offset}));
  EXPECT_EQ(pool.num_available(), 9);
  expect_block_pattern(keys.front(), /*block_id=*/0, /*pattern=*/51);
  expect_block_pattern(values.front(), /*block_id=*/0, /*pattern=*/151);
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       SparseIndexRegionsKeepLayerIdsAndGroupBoundaries) {
  const int64_t blocks_per_group = blocks_per_page();
  const int64_t blocks_per_index_page = static_cast<int64_t>(
      page_size_ / (kBlockSize * kIndexSize * sizeof(uint16_t)));
  ASSERT_EQ(blocks_per_group, 2 * blocks_per_index_page);
  auto [keys, values, indices] = create_indexed_model(
      "indexed", 2 * blocks_per_group, /*num_layers=*/3, {true, false, true});
  ASSERT_EQ(indices.size(), 3);
  ASSERT_TRUE(indices[0].defined());
  EXPECT_FALSE(indices[1].defined());
  ASSERT_TRUE(indices[2].defined());
  EXPECT_NE(indices[0].data_ptr(), indices[2].data_ptr());
  const offset_t next_offset = static_cast<offset_t>(page_size_);
  const offset_t invalid_offset = static_cast<offset_t>(2 * page_size_);
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_FALSE(registry_.map("indexed", {0, invalid_offset}));
  EXPECT_EQ(pool.num_available(), pool_pages());
  ASSERT_TRUE(registry_.map("indexed", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 0);
  EXPECT_TRUE(registry_.map("indexed", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 0);

  const std::vector<int64_t> blocks{0,
                                    blocks_per_index_page - 1,
                                    blocks_per_index_page,
                                    blocks_per_group - 1,
                                    blocks_per_group,
                                    2 * blocks_per_group - 1};
  for (size_t layer = 0; layer < keys.size(); ++layer) {
    for (size_t block = 0; block < blocks.size(); ++block) {
      const uint8_t pattern = static_cast<uint8_t>(10 + 20 * layer + block);
      fill_block_pattern(keys[layer], blocks[block], pattern);
      fill_block_pattern(values[layer], blocks[block], pattern + 70);
      if (indices[layer].defined()) {
        fill_block_pattern(indices[layer], blocks[block], pattern + 140);
      }
    }
  }
  EXPECT_FALSE(registry_.unmap("indexed", {0, invalid_offset}));
  EXPECT_EQ(pool.num_available(), 0);
  for (size_t layer = 0; layer < keys.size(); ++layer) {
    for (size_t block = 0; block < blocks.size(); ++block) {
      const uint8_t pattern = static_cast<uint8_t>(10 + 20 * layer + block);
      expect_block_pattern(keys[layer], blocks[block], pattern);
      expect_block_pattern(values[layer], blocks[block], pattern + 70);
      if (indices[layer].defined()) {
        expect_block_pattern(indices[layer], blocks[block], pattern + 140);
      }
    }
  }

  ASSERT_TRUE(registry_.unmap("indexed", {0}));
  EXPECT_EQ(pool.num_available(), 31);
  ASSERT_TRUE(registry_.map("indexed", {0}));
  EXPECT_EQ(pool.num_available(), 0);
  for (size_t layer = 0; layer < keys.size(); ++layer) {
    fill_block_pattern(keys[layer], /*block_id=*/0, /*pattern=*/200);
    fill_block_pattern(values[layer], /*block_id=*/0, /*pattern=*/201);
    if (indices[layer].defined()) {
      fill_block_pattern(indices[layer], /*block_id=*/0, /*pattern=*/202);
    }
    const uint8_t last_pattern = static_cast<uint8_t>(15 + 20 * layer);
    expect_block_pattern(keys[layer], 2 * blocks_per_group - 1, last_pattern);
    expect_block_pattern(
        values[layer], 2 * blocks_per_group - 1, last_pattern + 70);
    if (indices[layer].defined()) {
      expect_block_pattern(
          indices[layer], 2 * blocks_per_group - 1, last_pattern + 140);
    }
  }
  registry_.erase("indexed");
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       TransferOffsetsPreserveSparseIndexOwnership) {
  const int64_t blocks_per_group = blocks_per_page();
  auto [keys, values, indices] = create_indexed_model(
      "indexed", 2 * blocks_per_group, /*num_layers=*/3, {true, false, true});
  ASSERT_TRUE(registry_.map("indexed", {0, static_cast<offset_t>(page_size_)}));
  auto& pool = PhysicalPagePool::get_instance();
  SharedPhysicalPageMapping mapping;
  mapping.init(device_, pool.get_all_pages(), page_size_);
  ASSERT_TRUE(mapping.is_initialized());
  const std::vector<int64_t> blocks{
      1, blocks_per_group / 2 - 1, blocks_per_group / 2, blocks_per_group};
  for (size_t layer = 0; layer < keys.size(); ++layer) {
    for (int64_t block : blocks) {
      fill_block_pattern(keys[layer], block, /*pattern=*/31);
      fill_block_pattern(values[layer], block, /*pattern=*/41);
      const auto offsets = registry_.get_global_offsets_for_block(
          "indexed", static_cast<int64_t>(layer), block);
      ASSERT_TRUE(offsets.has_value());
      expect_global_block_pattern(mapping, offsets->k_offset, keys[layer], 31);
      expect_global_block_pattern(
          mapping, offsets->v_offset, values[layer], 41);
      ASSERT_EQ(offsets->index_offset.has_value(), indices[layer].defined());
      if (!indices[layer].defined()) {
        continue;
      }
      fill_block_pattern(indices[layer], block, /*pattern=*/51);
      EXPECT_EQ(
          offsets->index_offset.value() % page_size_,
          block * kBlockSize * kIndexSize * sizeof(uint16_t) % page_size_);
      expect_global_block_pattern(
          mapping, offsets->index_offset.value(), indices[layer], 51);
    }
  }
  ASSERT_TRUE(registry_.unmap("indexed", {0}));
  for (int64_t layer = 0; layer < 3; ++layer) {
    EXPECT_FALSE(registry_.get_global_offsets_for_block("indexed", layer, 1));
    const auto offsets = registry_.get_global_offsets_for_block(
        "indexed", layer, blocks_per_group);
    ASSERT_TRUE(offsets.has_value());
    EXPECT_EQ(offsets->index_offset.has_value(), layer != 1);
  }
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       ShortageKeepsKeyValueAndIndexMappingsAtomic) {
  create_model("busy", /*num_layers=*/1);
  create_indexed_model(
      "indexed", 2 * blocks_per_page(), /*num_layers=*/3, {true, false, true});
  ASSERT_TRUE(registry_.map("busy", {0}));
  const auto busy_offsets = registry_.get_global_offsets_for_block(
      "busy", /*layer_id=*/0, /*block_id=*/0, page_size_);
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), 60);
  const offset_t next_offset = static_cast<offset_t>(page_size_);
  EXPECT_FALSE(registry_.map("indexed", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 60);
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "busy", /*layer_id=*/0, /*block_id=*/0, page_size_),
            busy_offsets);
  ASSERT_TRUE(registry_.unmap("indexed", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 60);
  ASSERT_TRUE(registry_.unmap("busy", {0}));
  ASSERT_TRUE(registry_.map("indexed", {0, next_offset}));
  EXPECT_EQ(pool.num_available(), 0);
  registry_.erase("indexed");
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmIndexedKVCacheRegistryTest, TensorAllocatorSkipsSharedIndexLayers) {
  const std::vector<bool> index_layer_owned{false, true, false, true};
  const std::vector<CacheAllocationRow> rows{{BlockType::KV,
                                              Role::KEY,
                                              {0, 1, 2, 3},
                                              {kBlockSize, 1, kLatentSize},
                                              torch::kBFloat16},
                                             {BlockType::KV,
                                              Role::VALUE,
                                              {0, 1, 2, 3},
                                              {kBlockSize, 1, kRopeSize},
                                              torch::kBFloat16},
                                             {BlockType::KV,
                                              Role::INDEX,
                                              {1, 3},
                                              {kBlockSize, 1, kIndexSize},
                                              torch::kBFloat16}};
  auto allocator = create_vmm_kv_tensor_allocator(
      registry_, "indexed", {}, /*num_layers=*/4, rows, blocks_per_page());
  const std::vector<int64_t> key_shape{
      blocks_per_page(), kBlockSize, 1, kLatentSize};
  const std::vector<int64_t> value_shape{
      blocks_per_page(), kBlockSize, 1, kRopeSize};
  const std::vector<int64_t> index_shape{
      blocks_per_page(), kBlockSize, 1, kIndexSize};
  std::vector<torch::Tensor> indices(4);
  for (int64_t layer : {3, 0, 2, 1}) {
    allocator->begin_layer(layer);
    allocator->allocate(
        KVCacheTensorRole::KEY, key_shape, torch::kBFloat16, device_);
    allocator->allocate(
        KVCacheTensorRole::VALUE, value_shape, torch::kBFloat16, device_);
    if (index_layer_owned[layer]) {
      indices[layer] = allocator->allocate(
          KVCacheTensorRole::INDEX, index_shape, torch::kBFloat16, device_);
    }
  }
  allocator->begin_layer(2);
  EXPECT_DEATH(
      allocator->allocate(Role::INDEX, index_shape, torch::kBFloat16, device_),
      "does not own");
  ASSERT_TRUE(indices[1].defined());
  ASSERT_TRUE(indices[3].defined());
  EXPECT_NE(indices[1].data_ptr(), indices[3].data_ptr());
  ASSERT_TRUE(registry_.map("indexed", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 22);
  fill_block_pattern(indices[1], /*block_id=*/0, /*pattern=*/40);
  fill_block_pattern(indices[3], /*block_id=*/0, /*pattern=*/140);
  expect_block_pattern(indices[1], /*block_id=*/0, /*pattern=*/40);
  expect_block_pattern(indices[3], /*block_id=*/0, /*pattern=*/140);
  ASSERT_TRUE(registry_.unmap("indexed", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       DefaultIndexOwnershipMapsAllLayersAndRejectsTransfer) {
  const std::vector<int64_t> row_shape{kBlockSize, 1, kRopeSize};
  const std::vector<CacheAllocationRow> rows{
      {BlockType::KV, Role::KEY, {0, 1}, row_shape, torch::kBFloat16},
      {BlockType::KV, Role::VALUE, {0, 1}, row_shape, torch::kBFloat16},
      {BlockType::KV, Role::INDEX, {0, 1}, row_shape, torch::kBFloat16}};
  auto allocator = create_vmm_kv_tensor_allocator(
      registry_, "indexed", {}, /*num_layers=*/2, rows, blocks_per_page());
  const std::vector<int64_t> shape{blocks_per_page(), kBlockSize, 1, kRopeSize};
  std::vector<torch::Tensor> indices;
  for (size_t layer = 0; layer < 2; ++layer) {
    allocator->begin_layer(layer);
    allocator->allocate(
        KVCacheTensorRole::KEY, shape, torch::kBFloat16, device_);
    allocator->allocate(
        KVCacheTensorRole::VALUE, shape, torch::kBFloat16, device_);
    indices.emplace_back(allocator->allocate(
        KVCacheTensorRole::INDEX, shape, torch::kBFloat16, device_));
  }
  ASSERT_TRUE(registry_.map("indexed", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 56);
  fill_block_pattern(indices[0], /*block_id=*/0, /*pattern=*/41);
  fill_block_pattern(indices[1], /*block_id=*/0, /*pattern=*/141);
  expect_block_pattern(indices[0], /*block_id=*/0, /*pattern=*/41);
  expect_block_pattern(indices[1], /*block_id=*/0, /*pattern=*/141);
  EXPECT_EQ(registry_.get_global_offsets_for_block(
                "indexed",
                /*layer_id=*/0,
                /*block_id=*/0,
                kBlockSize * kRopeSize * sizeof(uint16_t)),
            std::make_pair(UINT64_MAX, UINT64_MAX));
  registry_.clear();
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       UnownedIndexWidthDoesNotChangeKVPageGeometry) {
  const int64_t blocks_per_group = blocks_per_page();
  const std::vector<int64_t> key_shape{
      blocks_per_group, kBlockSize, 1, kLatentSize};
  const std::vector<int64_t> value_shape{
      blocks_per_group, kBlockSize, 1, kRopeSize};
  const std::vector<int64_t> index_shape{blocks_per_group, kBlockSize, 1, 96};
  registry_.create_k_tensors("indexed", key_shape, torch::kBFloat16, 3);
  registry_.create_v_tensors("indexed", value_shape, torch::kBFloat16, 3);
  const auto indices = registry_.create_index_tensors(
      "indexed", index_shape, torch::kBFloat16, 3, {false, false, false});
  ASSERT_EQ(indices.size(), 3U);
  for (const torch::Tensor& index : indices) {
    EXPECT_FALSE(index.defined());
  }

  ASSERT_TRUE(registry_.map("indexed", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), 35);
  for (int64_t layer = 0; layer < 3; ++layer) {
    const auto offsets =
        registry_.get_global_offsets_for_block("indexed", layer, 1);
    ASSERT_TRUE(offsets.has_value());
    EXPECT_FALSE(offsets->index_offset.has_value());
  }
  registry_.erase("indexed");
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());

  registry_.create_k_tensors(
      "symmetric", value_shape, torch::kBFloat16, /*num_layers=*/3);
  registry_.create_v_tensors(
      "symmetric", value_shape, torch::kBFloat16, /*num_layers=*/3);
  registry_.create_index_tensors("symmetric",
                                 index_shape,
                                 torch::kBFloat16,
                                 /*num_layers=*/3,
                                 {false, false, false});
  ASSERT_TRUE(registry_.map("symmetric", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages() - 6);
  const size_t block_bytes = kBlockSize * kRopeSize * sizeof(uint16_t);
  for (int64_t layer = 0; layer < 3; ++layer) {
    const auto offsets =
        registry_.get_global_offsets_for_block("symmetric", layer, 1);
    ASSERT_TRUE(offsets.has_value());
    EXPECT_FALSE(offsets->index_offset.has_value());
    EXPECT_EQ(registry_.get_global_offsets_for_block(
                  "symmetric", layer, /*block_id=*/1, block_bytes),
              std::make_pair(offsets->k_offset, offsets->v_offset));
  }
  registry_.erase("symmetric");
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages());
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       AllocateKVCacheUsesSparseVirtualIndexRegions) {
  ASSERT_EQ(page_size_ % (kBlockSize * kRopeSize * sizeof(uint16_t)), 0);
  const int64_t blocks_per_group = blocks_per_page();
  const std::vector<bool> index_layer_owned{true, false, true};

  KVCacheCapacity capacity;
  capacity.n_blocks(2 * blocks_per_group).block_size(kBlockSize);
  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa")
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(64)
      .kv_lora_rank(kLatentSize)
      .qk_rope_head_dim(kRopeSize)
      .index_n_heads(1)
      .index_head_dim(kIndexSize);
  model_args.n_layers(3).index_topk(4).indexer_enabled_layers({1, 0, 1});
  CacheLayoutOptions layout_options;
  layout_options.block_size = kBlockSize;
  const ModelCacheLayout layout(model_args, layout_options);
  const KVCacheShape shape(capacity, layout);
  ASSERT_EQ(
      shape.key_cache_shape(),
      (std::vector<int64_t>{2 * blocks_per_group, kBlockSize, 1, kLatentSize}));
  ASSERT_EQ(
      shape.value_cache_shape(),
      (std::vector<int64_t>{2 * blocks_per_group, kBlockSize, 1, kRopeSize}));
  ASSERT_EQ(
      shape.index_cache_shape(),
      (std::vector<int64_t>{2 * blocks_per_group, kBlockSize, 1, kIndexSize}));

  auto virtual_allocator = create_vmm_kv_tensor_allocator(
      registry_, "indexed", CacheNamespace::MAIN, layout, capacity.n_blocks());
  auto allocator = std::make_shared<RecordingForwardingKVTensorAllocator>(
      std::move(virtual_allocator));
  KVCacheCreateOptions options(layout);
  options.device(device_)
      .model_id("indexed")
      .enable_vmm_kvcache(true)
      .tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);
  ASSERT_EQ(caches.size(), 3U);
  ASSERT_TRUE(caches[0].get_index_cache().defined());
  EXPECT_FALSE(caches[1].get_index_cache().defined());
  ASSERT_TRUE(caches[2].get_index_cache().defined());
  ASSERT_EQ(allocator->roles(),
            (std::vector<KVCacheTensorRole>{KVCacheTensorRole::KEY,
                                            KVCacheTensorRole::VALUE,
                                            KVCacheTensorRole::INDEX,
                                            KVCacheTensorRole::KEY,
                                            KVCacheTensorRole::VALUE,
                                            KVCacheTensorRole::KEY,
                                            KVCacheTensorRole::VALUE,
                                            KVCacheTensorRole::INDEX}));
  EXPECT_EQ(caches[0].get_k_cache().data_ptr(),
            allocator->tensors()[0].data_ptr());
  EXPECT_EQ(caches[0].get_v_cache().data_ptr(),
            allocator->tensors()[1].data_ptr());
  EXPECT_EQ(caches[0].get_index_cache().data_ptr(),
            allocator->tensors()[2].data_ptr());
  EXPECT_EQ(caches[1].get_k_cache().data_ptr(),
            allocator->tensors()[3].data_ptr());
  EXPECT_EQ(caches[1].get_v_cache().data_ptr(),
            allocator->tensors()[4].data_ptr());
  EXPECT_EQ(caches[2].get_k_cache().data_ptr(),
            allocator->tensors()[5].data_ptr());
  EXPECT_EQ(caches[2].get_v_cache().data_ptr(),
            allocator->tensors()[6].data_ptr());
  EXPECT_EQ(caches[2].get_index_cache().data_ptr(),
            allocator->tensors()[7].data_ptr());
  EXPECT_EQ(caches[0].get_k_cache().scalar_type(), torch::kBFloat16);
  EXPECT_EQ(caches[0].get_v_cache().scalar_type(), torch::kBFloat16);
  EXPECT_EQ(caches[0].get_index_cache().scalar_type(), torch::kBFloat16);
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), pool_pages());

  ASSERT_TRUE(registry_.map("indexed", {0}));
  EXPECT_EQ(pool.num_available(), 31);
  for (size_t layer = 0; layer < caches.size(); ++layer) {
    const uint8_t pattern = static_cast<uint8_t>(10 + layer * 20);
    fill_block_pattern(
        caches[layer].get_k_cache(), blocks_per_group - 1, pattern);
    fill_block_pattern(
        caches[layer].get_v_cache(), blocks_per_group - 1, pattern + 70);
    if (index_layer_owned[layer]) {
      fill_block_pattern(
          caches[layer].get_index_cache(), blocks_per_group - 1, pattern + 140);
    }
  }
  for (size_t layer = 0; layer < caches.size(); ++layer) {
    const uint8_t pattern = static_cast<uint8_t>(10 + layer * 20);
    expect_block_pattern(
        caches[layer].get_k_cache(), blocks_per_group - 1, pattern);
    expect_block_pattern(
        caches[layer].get_v_cache(), blocks_per_group - 1, pattern + 70);
    if (index_layer_owned[layer]) {
      expect_block_pattern(
          caches[layer].get_index_cache(), blocks_per_group - 1, pattern + 140);
    }
  }
  ASSERT_TRUE(registry_.unmap("indexed", {0}));
  EXPECT_EQ(pool.num_available(), pool_pages());
  registry_.erase("indexed");
}

TEST_F(VmmMLAKVCacheRegistryTest,
       MappingGroupUsesCommonGeometryForEveryMember) {
  const int64_t blocks_per_group = static_cast<int64_t>(page_size_);
  const std::vector<int64_t> target_shape{2 * blocks_per_group, 2};
  const std::vector<int64_t> draft_shape{2 * blocks_per_group, 1};
  auto target_keys = registry_.create_k_tensors(
      "target", target_shape, torch::kUInt8, /*num_layers=*/1);
  auto target_values = registry_.create_v_tensors(
      "target", target_shape, torch::kUInt8, /*num_layers=*/1);
  auto draft_keys = registry_.create_k_tensors(
      "draft", draft_shape, torch::kUInt8, /*num_layers=*/1);
  auto draft_values = registry_.create_v_tensors(
      "draft", draft_shape, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(registry_.bind_mapping_group("target", {"target", "draft"}));
  EXPECT_TRUE(registry_.bind_mapping_group("target", {"draft", "target"}));
  EXPECT_TRUE(registry_.can_prepare_mapping("target", {0}));
  EXPECT_TRUE(registry_.can_prepare_mapping("draft", {0}));
  ASSERT_TRUE(registry_.map("target", {0, static_cast<offset_t>(page_size_)}));
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), pool_pages() - 12);
  EXPECT_FALSE(registry_.can_prepare_mapping("draft", {0}));
  EXPECT_TRUE(registry_.map("draft", {0}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 12);

  for (int64_t block : {int64_t{0},
                        blocks_per_group - 1,
                        blocks_per_group,
                        2 * blocks_per_group - 1}) {
    fill_block_pattern(target_keys.front(), block, /*pattern=*/17);
    fill_block_pattern(target_values.front(), block, /*pattern=*/27);
    fill_block_pattern(draft_keys.front(), block, /*pattern=*/37);
    fill_block_pattern(draft_values.front(), block, /*pattern=*/47);
    const auto target_offsets =
        registry_.get_global_offsets_for_block("target", /*layer_id=*/0, block);
    const auto draft_offsets =
        registry_.get_global_offsets_for_block("draft", /*layer_id=*/0, block);
    ASSERT_TRUE(target_offsets.has_value());
    ASSERT_TRUE(draft_offsets.has_value());
    EXPECT_NE(target_offsets->k_offset, draft_offsets->k_offset);
    EXPECT_NE(target_offsets->v_offset, draft_offsets->v_offset);
    expect_block_pattern(target_keys.front(), block, /*pattern=*/17);
    expect_block_pattern(target_values.front(), block, /*pattern=*/27);
    expect_block_pattern(draft_keys.front(), block, /*pattern=*/37);
    expect_block_pattern(draft_values.front(), block, /*pattern=*/47);
  }

  ASSERT_TRUE(registry_.unmap("draft", {0}));
  EXPECT_EQ(pool.num_available(), pool_pages() - 6);
  EXPECT_FALSE(registry_.get_global_offsets_for_block(
      "target", /*layer_id=*/0, /*block_id=*/0));
  EXPECT_FALSE(registry_.get_global_offsets_for_block(
      "draft", /*layer_id=*/0, /*block_id=*/0));
  expect_block_pattern(target_keys.front(), blocks_per_group, /*pattern=*/17);
  expect_block_pattern(draft_keys.front(), blocks_per_group, /*pattern=*/37);
  registry_.erase("target");
  EXPECT_FALSE(registry_.num_layers("target"));
  EXPECT_FALSE(registry_.num_layers("draft"));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmMLAKVCacheRegistryTest, MappingGroupShortageRollsBackEveryMember) {
  const int64_t blocks_per_group = static_cast<int64_t>(page_size_);
  const std::vector<int64_t> target_shape{3 * blocks_per_group, 2};
  const std::vector<int64_t> draft_shape{3 * blocks_per_group, 1};
  registry_.create_k_tensors(
      "target", target_shape, torch::kUInt8, /*num_layers=*/1);
  registry_.create_v_tensors(
      "target", target_shape, torch::kUInt8, /*num_layers=*/1);
  registry_.create_k_tensors(
      "draft", draft_shape, torch::kUInt8, /*num_layers=*/1);
  registry_.create_v_tensors(
      "draft", draft_shape, torch::kUInt8, /*num_layers=*/1);
  create_model("busy", /*num_layers=*/1);
  ASSERT_TRUE(registry_.bind_mapping_group("target", {"target", "draft"}));
  ASSERT_TRUE(registry_.map("busy", {0}));
  const auto busy_offsets = registry_.get_global_offsets_for_block(
      "busy", /*layer_id=*/0, /*block_id=*/0);
  const std::vector<offset_t> offsets{0,
                                      static_cast<offset_t>(page_size_),
                                      static_cast<offset_t>(2 * page_size_)};
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_FALSE(registry_.map("target", offsets));
  EXPECT_EQ(pool.num_available(), pool_pages() - 2);
  EXPECT_TRUE(registry_.can_prepare_mapping("target", offsets));
  EXPECT_FALSE(registry_.get_global_offsets_for_block(
      "target", /*layer_id=*/0, /*block_id=*/0));
  EXPECT_FALSE(registry_.get_global_offsets_for_block(
      "draft", /*layer_id=*/0, /*block_id=*/0));
  const auto preserved_busy_offsets = registry_.get_global_offsets_for_block(
      "busy", /*layer_id=*/0, /*block_id=*/0);
  ASSERT_TRUE(busy_offsets.has_value());
  ASSERT_TRUE(preserved_busy_offsets.has_value());
  EXPECT_EQ(busy_offsets->k_offset, preserved_busy_offsets->k_offset);
  EXPECT_EQ(busy_offsets->v_offset, preserved_busy_offsets->v_offset);
  ASSERT_TRUE(registry_.unmap("target", offsets));
  EXPECT_EQ(pool.num_available(), pool_pages() - 2);
  ASSERT_TRUE(registry_.unmap("busy", {0}));
  ASSERT_TRUE(registry_.map("target", offsets));
  EXPECT_EQ(pool.num_available(), 0);
  registry_.erase("draft");
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmKVRegistryTest,
       MappingGroupsRejectMissingDuplicateAndAlreadyMappedMembers) {
  create_model("target", /*num_layers=*/1);
  create_model("draft", /*num_layers=*/1);
  EXPECT_FALSE(registry_.bind_mapping_group("target", {}));
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"draft"}));
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target", "target"}));
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target", "missing"}));
  ASSERT_TRUE(registry_.map("draft", {0}));
  EXPECT_FALSE(registry_.unmap_blocks("draft", {}, {0}));
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target", "draft"}));
  ASSERT_TRUE(registry_.unmap("draft", {0}));
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target", "draft"}));
  registry_.erase("draft");
  create_model("draft", /*num_layers=*/1);
  ASSERT_TRUE(registry_.bind_mapping_group("target", {"target", "draft"}));
  EXPECT_FALSE(registry_.map_blocks("target", {}, {0}));
  EXPECT_FALSE(registry_.bind_mapping_group("draft", {"target", "draft"}));
  EXPECT_FALSE(registry_.bind_mapping_group("target", {"target"}));
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       SparseKeyValueRegionsPreserveFullAttentionLayerIds) {
  const int64_t blocks_per_group = static_cast<int64_t>(page_size_);
  const std::vector<int64_t> shape{blocks_per_group, 1};
  const std::vector<bool> layer_owned{false, true, false, true};
  auto keys = registry_.create_k_tensors(
      "hybrid", shape, torch::kUInt8, /*num_layers=*/4, layer_owned);
  auto values = registry_.create_v_tensors(
      "hybrid", shape, torch::kUInt8, /*num_layers=*/4, layer_owned);
  ASSERT_EQ(keys.size(), layer_owned.size());
  ASSERT_EQ(values.size(), layer_owned.size());
  for (size_t layer = 0; layer < layer_owned.size(); ++layer) {
    EXPECT_EQ(keys[layer].defined(), layer_owned[layer]);
    EXPECT_EQ(values[layer].defined(), layer_owned[layer]);
  }
  ASSERT_TRUE(registry_.map("hybrid", {0}));
  auto& pool = PhysicalPagePool::get_instance();
  EXPECT_EQ(pool.num_available(), pool_pages() - 4);
  for (int64_t layer : {int64_t{0}, int64_t{2}}) {
    EXPECT_FALSE(registry_.get_global_offsets_for_block(
        "hybrid", layer, /*block_id=*/0));
    EXPECT_EQ(registry_.get_global_offsets_for_block(
                  "hybrid", layer, /*block_id=*/0, /*block_size=*/1),
              std::make_pair(UINT64_MAX, UINT64_MAX));
  }
  for (int64_t layer : {int64_t{1}, int64_t{3}}) {
    fill_block_pattern(keys[layer], blocks_per_group - 1, /*pattern=*/61);
    fill_block_pattern(values[layer], blocks_per_group - 1, /*pattern=*/71);
    EXPECT_TRUE(registry_.get_global_offsets_for_block(
        "hybrid", layer, blocks_per_group - 1));
    expect_block_pattern(keys[layer], blocks_per_group - 1, /*pattern=*/61);
    expect_block_pattern(values[layer], blocks_per_group - 1, /*pattern=*/71);
  }
  ASSERT_TRUE(registry_.unmap("hybrid", {0}));
  EXPECT_EQ(pool.num_available(), pool_pages());
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       TensorAllocatorSkipsLinearAttentionLayers) {
  const std::vector<CacheAllocationRow> rows{
      {BlockType::KV, Role::KEY, {1, 3}, {1}, torch::kBFloat16},
      {BlockType::KV, Role::VALUE, {1, 3}, {1}, torch::kBFloat16},
      {BlockType::KV, Role::INDEX, {1, 3}, {1}, torch::kBFloat16}};
  auto allocator =
      create_vmm_kv_tensor_allocator(registry_,
                                     "hybrid",
                                     {},
                                     /*num_layers=*/4,
                                     rows,
                                     page_size_ / sizeof(uint16_t));
  const std::vector<int64_t> shape{
      static_cast<int64_t>(page_size_ / sizeof(uint16_t)), 1};
  std::vector<torch::Tensor> keys;
  std::vector<torch::Tensor> values;
  std::vector<torch::Tensor> indices;
  keys.reserve(2);
  values.reserve(2);
  indices.reserve(2);
  for (int64_t layer : {1, 3}) {
    allocator->begin_layer(layer);
    keys.emplace_back(allocator->allocate(
        KVCacheTensorRole::KEY, shape, torch::kBFloat16, device_));
    values.emplace_back(allocator->allocate(
        KVCacheTensorRole::VALUE, shape, torch::kBFloat16, device_));
    indices.emplace_back(allocator->allocate(
        KVCacheTensorRole::INDEX, shape, torch::kBFloat16, device_));
  }
  EXPECT_NE(keys[0].data_ptr(), keys[1].data_ptr());
  EXPECT_NE(values[0].data_ptr(), values[1].data_ptr());
  EXPECT_NE(indices[0].data_ptr(), indices[1].data_ptr());
  ASSERT_TRUE(registry_.map("hybrid", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages() - 6);
  for (size_t index = 0; index < keys.size(); ++index) {
    fill_block_pattern(keys[index], /*block_id=*/0, /*pattern=*/81);
    fill_block_pattern(values[index], /*block_id=*/0, /*pattern=*/91);
    fill_block_pattern(indices[index], /*block_id=*/0, /*pattern=*/101);
    expect_block_pattern(keys[index], /*block_id=*/0, /*pattern=*/81);
    expect_block_pattern(values[index], /*block_id=*/0, /*pattern=*/91);
    expect_block_pattern(indices[index], /*block_id=*/0, /*pattern=*/101);
    const auto offsets = registry_.get_global_offsets_for_block(
        "hybrid", static_cast<int64_t>(2 * index + 1), /*block_id=*/0);
    ASSERT_TRUE(offsets.has_value());
    EXPECT_TRUE(offsets->index_offset.has_value());
  }
  EXPECT_FALSE(registry_.get_global_offsets_for_block(
      "hybrid", /*layer_id=*/0, /*block_id=*/0));
  EXPECT_FALSE(registry_.get_global_offsets_for_block(
      "hybrid", /*layer_id=*/2, /*block_id=*/0));
}

TEST_F(VmmIndexedKVCacheRegistryTest,
       TensorAllocatorRestrictsIndexToFullAttentionLayers) {
  const std::vector<CacheAllocationRow> rows{
      {BlockType::KV, Role::KEY, {1, 3}, {1}, torch::kBFloat16},
      {BlockType::KV, Role::VALUE, {1, 3}, {1}, torch::kBFloat16},
      {BlockType::KV, Role::INDEX, {1}, {1}, torch::kBFloat16}};
  auto allocator =
      create_vmm_kv_tensor_allocator(registry_,
                                     "hybrid",
                                     {},
                                     /*num_layers=*/4,
                                     rows,
                                     page_size_ / sizeof(uint16_t));
  const std::vector<int64_t> shape{
      static_cast<int64_t>(page_size_ / sizeof(uint16_t)), 1};
  for (int64_t layer : {1, 3}) {
    allocator->begin_layer(layer);
    allocator->allocate(
        KVCacheTensorRole::KEY, shape, torch::kBFloat16, device_);
    allocator->allocate(
        KVCacheTensorRole::VALUE, shape, torch::kBFloat16, device_);
  }
  allocator->begin_layer(1);
  auto indices = allocator->allocate(
      KVCacheTensorRole::INDEX, shape, torch::kBFloat16, device_);
  ASSERT_TRUE(registry_.map("hybrid", {0}));
  EXPECT_EQ(PhysicalPagePool::get_instance().num_available(), pool_pages() - 5);
  fill_block_pattern(indices, /*block_id=*/0, /*pattern=*/111);
  expect_block_pattern(indices, /*block_id=*/0, /*pattern=*/111);
  const auto indexed_offsets = registry_.get_global_offsets_for_block(
      "hybrid", /*layer_id=*/1, /*block_id=*/0);
  ASSERT_TRUE(indexed_offsets.has_value());
  EXPECT_TRUE(indexed_offsets->index_offset.has_value());
  const auto non_indexed_offsets = registry_.get_global_offsets_for_block(
      "hybrid", /*layer_id=*/3, /*block_id=*/0);
  ASSERT_TRUE(non_indexed_offsets.has_value());
  EXPECT_FALSE(non_indexed_offsets->index_offset.has_value());
}

}  // namespace
}  // namespace xllm
