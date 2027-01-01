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

#include "core/kv_cache/storage/kv_cache.h"

#include <gtest/gtest.h>

#if defined(USE_NPU)
#include <pybind11/embed.h>

#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif
#endif

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/cache_partition_builder.h"
#include "core/kv_cache/layout/deepseek_v4_cache_policy.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/storage/deepseek_v4_kv_cache_impl.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"
#include "core/kv_cache/storage/kv_cache_tensor_factory.h"
#include "core/kv_cache/storage/kv_cache_tensors.h"
#include "core/kv_cache/storage/kv_tensor_allocator.h"
#include "core/kv_cache/storage/linear_state_slot_table.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/util/scope_guard.h"
#include "core/util/tensor_helper.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "tests/core/kv_cache/dcp_indexer_test_fixture.h"
#include "worker.pb.h"

namespace xllm {

namespace {

class DcpIndexerShapeTest : public test::DcpIndexerConfigTest {};

std::vector<int64_t> shape_vec(const torch::Tensor& tensor) {
  return tensor.sizes().vec();
}

std::vector<int64_t> dsv4_block_shape(int64_t block_count,
                                      int64_t block_size,
                                      int64_t n_heads,
                                      int64_t head_dim) {
#if defined(USE_MLU)
  return {block_count, n_heads, block_size, head_dim};
#else
  return {block_count, block_size, n_heads, head_dim};
#endif
}

class IndexerCacheDtypeConfigGuard final {
 public:
  explicit IndexerCacheDtypeConfigGuard(const std::string& indexer_cache_dtype)
      : old_indexer_cache_dtype_(
            KVCacheConfig::get_instance().indexer_cache_dtype()) {
    KVCacheConfig::get_instance().indexer_cache_dtype(indexer_cache_dtype);
  }

  ~IndexerCacheDtypeConfigGuard() {
    KVCacheConfig::get_instance().indexer_cache_dtype(old_indexer_cache_dtype_);
  }

 private:
  std::string old_indexer_cache_dtype_;
};

class PrefixCacheConfigGuard final {
 public:
  explicit PrefixCacheConfigGuard(bool enable)
      : old_enable_prefix_cache_(
            KVCacheConfig::get_instance().enable_prefix_cache()) {
    KVCacheConfig::get_instance().enable_prefix_cache(enable);
  }

  ~PrefixCacheConfigGuard() {
    KVCacheConfig::get_instance().enable_prefix_cache(old_enable_prefix_cache_);
  }

 private:
  bool old_enable_prefix_cache_;
};

void ExpectTensorGroup(const KVCache& cache,
                       KVCacheTensorRole role,
                       BlockType expected_block_type) {
  const auto tensors = cache.get_cache_tensors();
  const auto it = std::find_if(
      tensors.begin(), tensors.end(), [role](const KVCacheTensor& tensor) {
        return tensor.role == role;
      });
  ASSERT_NE(it, tensors.end()) << "missing role=" << role.to_string();
  EXPECT_EQ(it->group_id, cache_group_id(expected_block_type))
      << "role=" << role.to_string();
}

class RecordingKVTensorAllocator final : public KVTensorAllocator {
 public:
  explicit RecordingKVTensorAllocator(
      bool fill_index_scale_with_nonzero = false,
      bool fill_index_cache_with_nonzero = false)
      : fill_index_scale_with_nonzero_(fill_index_scale_with_nonzero),
        fill_index_cache_with_nonzero_(fill_index_cache_with_nonzero) {}

  struct Request {
    KVCacheTensorRole role;
    std::vector<int64_t> shape;
    torch::ScalarType dtype;
    torch::Device device;
  };

  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    requests.emplace_back(Request{role, shape, dtype, device});
    const bool fill_nonzero =
        (role == KVCacheTensorRole::INDEX_SCALE &&
         fill_index_scale_with_nonzero_) ||
        (role == KVCacheTensorRole::INDEX && fill_index_cache_with_nonzero_);
    torch::Tensor tensor =
        fill_nonzero
            ? torch::full(shape, 7.0, torch::dtype(dtype).device(device))
            : torch::zeros(shape, torch::dtype(dtype).device(device));
    tensors.emplace_back(tensor);
    return tensor;
  }

  std::vector<Request> requests;
  std::vector<torch::Tensor> tensors;

 private:
  bool fill_index_scale_with_nonzero_;
  bool fill_index_cache_with_nonzero_;
};

void expect_virtual_hybrid_cache(const torch::Device& device) {
  KVCacheCapacity capacity;
  capacity.n_blocks(4).block_size(4).num_linear_state_blocks(3);
  ModelArgs args;
  args.model_type("qwen3_5")
      .n_layers(4)
      .n_heads(2)
      .n_kv_heads(2)
      .head_dim(4)
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3)
      .mamba_ssm_dtype("float32")
      .layer_types({"full_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"});
  CacheLayoutOptions layout_options;
  layout_options.block_size = capacity.block_size();
  const ModelCacheLayout layout(args, layout_options);
  const KVCacheShape shape(capacity, layout);
  auto allocator = std::make_shared<RecordingKVTensorAllocator>();
  KVCacheCreateOptions options(layout);
  options.device(device)
      .model_id("virtual-hybrid")
      .enable_vmm_kvcache(true)
      .tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 4U);
  ASSERT_EQ(allocator->requests.size(), 8U);
  EXPECT_EQ(allocator->requests[0].role, KVCacheTensorRole::KEY);
  EXPECT_EQ(allocator->requests[1].role, KVCacheTensorRole::VALUE);
  EXPECT_EQ(allocator->requests[6].role, KVCacheTensorRole::KEY);
  EXPECT_EQ(allocator->requests[7].role, KVCacheTensorRole::VALUE);
  EXPECT_EQ(caches[0].get_k_cache().data_ptr(),
            allocator->tensors[0].data_ptr());
  EXPECT_EQ(caches[3].get_k_cache().data_ptr(),
            allocator->tensors[6].data_ptr());
  for (int64_t layer_id : {1, 2}) {
    SCOPED_TRACE(layer_id);
    const torch::Tensor conv = caches[layer_id].get_conv_cache();
    const torch::Tensor ssm = caches[layer_id].get_ssm_cache();
    EXPECT_EQ(allocator->requests[2 * layer_id].role, KVCacheTensorRole::CONV);
    EXPECT_EQ(allocator->requests[2 * layer_id + 1].role,
              KVCacheTensorRole::SSM);
    EXPECT_EQ(conv.data_ptr(), allocator->tensors[2 * layer_id].data_ptr());
    EXPECT_EQ(ssm.data_ptr(), allocator->tensors[2 * layer_id + 1].data_ptr());
    EXPECT_EQ(conv.sizes().vec(), shape.conv_cache_shape());
    EXPECT_EQ(ssm.sizes().vec(), shape.ssm_cache_shape());
    EXPECT_EQ(ssm.scalar_type(), torch::kFloat32);
    EXPECT_EQ(conv.count_nonzero().item<int64_t>(), 0);
    EXPECT_EQ(ssm.count_nonzero().item<int64_t>(), 0);
  }
  caches[1].get_ssm_cache().fill_(3.0);
  EXPECT_EQ(caches[2].get_ssm_cache().count_nonzero().item<int64_t>(), 0);
}

#if defined(USE_MLU)
// MLU merges the per-block compressed split states into a single owning tensor
// and exposes them through the COMPRESS_STATE / COMPRESS_INDEX_STATE transfer
// roles. The common layout test delegates these platform-specific checks here
// so that the shared test body stays free of scattered #if blocks.
void ExpectMluCompressedStateLayout(const std::vector<KVCache>& caches,
                                    int64_t swa_count,
                                    int64_t block_size,
                                    int64_t head_dim,
                                    int64_t index_head_dim) {
  // c4 layer: merged owning tensor [swa, block, 4 * dim]; split getters are
  // narrow views into it (sizes unchanged).
  EXPECT_EQ(shape_vec(caches[1].get_compress_state()),
            (std::vector<int64_t>{swa_count, block_size, 4 * head_dim}));
  EXPECT_EQ(shape_vec(caches[1].get_compress_index_state()),
            (std::vector<int64_t>{swa_count, block_size, 4 * index_head_dim}));
  EXPECT_TRUE(caches[1].get_compress_state().is_contiguous());
  EXPECT_TRUE(caches[1].get_compress_index_state().is_contiguous());

  // c128 layer: no index state.
  EXPECT_EQ(shape_vec(caches[2].get_compress_state()),
            (std::vector<int64_t>{swa_count, block_size, 2 * head_dim}));
  EXPECT_FALSE(caches[2].get_compress_index_state().defined());

  ExpectTensorGroup(
      caches[1], KVCacheTensorRole::COMPRESS_STATE, BlockType::SWA);
  ExpectTensorGroup(
      caches[1], KVCacheTensorRole::COMPRESS_INDEX_STATE, BlockType::SWA);
  const std::vector<KVCacheTensor> c4_transfer_tensors =
      caches[1].get_cache_tensors();
  ASSERT_EQ(c4_transfer_tensors.size(), 5U);
  EXPECT_TRUE(c4_transfer_tensors[3].tensor.is_contiguous());
  EXPECT_TRUE(c4_transfer_tensors[4].tensor.is_contiguous());
  EXPECT_EQ(c4_transfer_tensors[3].tensor.data_ptr(),
            caches[1].get_compress_state().data_ptr());
  EXPECT_EQ(c4_transfer_tensors[4].tensor.data_ptr(),
            caches[1].get_compress_index_state().data_ptr());

  ExpectTensorGroup(
      caches[2], KVCacheTensorRole::COMPRESS_STATE, BlockType::SWA);
  EXPECT_EQ(caches[2].get_cache_tensors().size(), 3U);
}
#endif

}  // namespace

#if !defined(USE_MLU) && !defined(USE_NPU)
TEST(NativeKVCacheTest, FP8PagesMatchBudgetAndKeepLinearStateDtypes) {
  ModelArgs args;
  args.model_type("qwen3_5_text")
      .n_layers(4)
      .n_heads(24)
      .n_kv_heads(4)
      .head_dim(256)
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(4)
      .linear_conv_kernel_dim(3)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions estimate;
  estimate.kv_cache_dtype = "fp8_e4m3";
  estimate.dtype = torch::kFloat16;
  estimate.block_size = 16;
  estimate.cache_size_in_bytes = 1024 * 1024;
  estimate.max_seqs_per_batch = 4;
  const KVCacheCapacity capacity = KVCacheEstimator(args).estimate(estimate);
  const KVCacheShape shape(capacity, args, /*world_size=*/1);
  const auto paged = build_paged_cache_partition("",
                                                 *capacity.model_layout(),
                                                 estimate.block_size,
                                                 /*enable_prefix_cache=*/true);
  ASSERT_TRUE(paged.has_value());
  ASSERT_EQ(paged->components().size(), 2U);
  for (const auto role : {CacheComponentRole::KEY, CacheComponentRole::VALUE}) {
    const auto* component = paged->find_component(role);
    ASSERT_NE(component, nullptr);
    EXPECT_EQ(component->dtype, CacheScalarType::FLOAT8_E4M3FN);
    EXPECT_EQ(component->layers, (std::vector<int32_t>{1, 3}));
  }
  const auto recurrent =
      build_recurrent_cache_partition("",
                                      *capacity.model_layout(),
                                      /*checkpoint_stride=*/16,
                                      /*enable_prefix_cache=*/true);
  ASSERT_TRUE(recurrent.has_value());
  const auto* conv_component =
      recurrent->find_component(CacheComponentRole::CONV);
  const auto* ssm_component =
      recurrent->find_component(CacheComponentRole::SSM);
  ASSERT_NE(conv_component, nullptr);
  ASSERT_NE(ssm_component, nullptr);
  EXPECT_EQ(conv_component->dtype, CacheScalarType::FLOAT16);
  EXPECT_EQ(ssm_component->dtype, CacheScalarType::FLOAT32);
  KVCacheCreateOptions options(*capacity.model_layout());
  options.device(torch::Device(torch::kCPU));
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);
  ASSERT_EQ(caches.size(), 4U);
  int64_t state_bytes = 0;
  for (int64_t layer : {0, 2}) {
    const auto conv = caches[layer].get_conv_cache();
    const auto ssm = caches[layer].get_ssm_cache();
    EXPECT_EQ(conv.scalar_type(), estimate.dtype);
    EXPECT_EQ(ssm.scalar_type(), torch::kFloat32);
    state_bytes += conv.nbytes() + ssm.nbytes();
  }
  EXPECT_EQ(state_bytes, capacity.linear_cache_size_in_bytes());
  for (int64_t layer : {1, 3}) {
    const torch::Tensor key = caches[layer].get_k_cache();
    const torch::Tensor value = caches[layer].get_v_cache();
    EXPECT_EQ(key.scalar_type(), torch::kFloat8_e4m3fn);
    EXPECT_EQ(key.size(/*dim=*/3), 256);
    EXPECT_FALSE(caches[layer].get_k_cache_scale().has_value());
    EXPECT_EQ(value.scalar_type(), torch::kFloat8_e4m3fn);
    EXPECT_FALSE(caches[layer].get_v_cache_scale().has_value());
    EXPECT_EQ(
        key.nbytes() + value.nbytes(),
        capacity.n_blocks() * capacity.block_size() * capacity.slot_size());
    EXPECT_EQ(key.view(torch::kByte).count_nonzero().item<int64_t>(), 0);
    EXPECT_EQ(value.view(torch::kByte).count_nonzero().item<int64_t>(), 0);
  }
  options.conv_dtype(std::nullopt);
  EXPECT_DEATH(create_linear_attention_kv_cache_tensors(shape, options),
               "model dtype for Conv state");
}
#endif

TEST(DeepSeekV4StateCacheTest, SplitStateReturnsInputViews) {
  torch::Tensor kv = torch::tensor({{{1.0F}}, {{2.0F}}, {{3.0F}}});
  torch::Tensor score = torch::tensor({{{4.0F}}, {{5.0F}}, {{6.0F}}});
  DeepSeekV4StateCache state = DeepSeekV4StateCache::from_split(kv, score);

  EXPECT_EQ(state.kv().data_ptr(), kv.data_ptr());
  EXPECT_EQ(state.score().data_ptr(), score.data_ptr());
  EXPECT_FALSE(state.packed().defined());
}

TEST(DeepSeekV4StateCacheTest, PackedStateReturnsWritableViews) {
  torch::Tensor packed = torch::arange(24, torch::kFloat32).reshape({3, 2, 4});
  DeepSeekV4StateCache state = DeepSeekV4StateCache::from_packed(
      packed, torch::Tensor(), torch::Tensor());

  EXPECT_EQ(shape_vec(state.kv()), (std::vector<int64_t>{3, 2, 2}));
  EXPECT_EQ(shape_vec(state.score()), (std::vector<int64_t>{3, 2, 2}));
  EXPECT_EQ(state.kv().storage().unsafeGetStorageImpl(),
            state.packed().storage().unsafeGetStorageImpl());
  EXPECT_EQ(state.score().storage().unsafeGetStorageImpl(),
            state.packed().storage().unsafeGetStorageImpl());
  state.kv().fill_(42.0F);
  EXPECT_TRUE(torch::equal(
      state.packed().narrow(/*dim=*/2, /*start=*/0, /*length=*/2), state.kv()));
  state.packed().narrow(/*dim=*/2, /*start=*/2, /*length=*/2).fill_(17.0F);
  EXPECT_TRUE(torch::equal(state.score(), torch::full({3, 2, 2}, 17.0F)));
}

TEST(DeepSeekV4StateCacheTest, MissingPackedReturnsSplitViews) {
  torch::Tensor kv = torch::tensor({{{1.0F}}, {{2.0F}}});
  torch::Tensor score = torch::tensor({{{3.0F}}, {{4.0F}}});
  DeepSeekV4StateCache state =
      DeepSeekV4StateCache::from_packed(torch::Tensor(), kv, score);

  EXPECT_EQ(state.kv().data_ptr(), kv.data_ptr());
  EXPECT_EQ(state.score().data_ptr(), score.data_ptr());
  EXPECT_FALSE(state.packed().defined());
}

#if !defined(USE_MLU) && !defined(USE_NPU)
class GenericIndexerAllocationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    KVCacheCapacity capacity;
    capacity.n_blocks(2).block_size(4);
    ModelArgs model_args;
    model_args.model_type("glm_moe_dsa")
        .enable_mla(true)
        .n_heads(8)
        .n_kv_heads(2)
        .head_dim(8)
        .kv_lora_rank(8)
        .qk_rope_head_dim(4)
        .index_n_heads(1)
        .index_head_dim(4);
    shape_ = KVCacheShape(capacity, model_args, /*world_size=*/1);
    allocator_ = std::make_shared<RecordingKVTensorAllocator>(
        /*fill_index_scale_with_nonzero=*/false,
        /*fill_index_cache_with_nonzero=*/true);
    options_.device(torch::Device(torch::kCPU))
        .dtype(torch::kBFloat16)
        .num_layers(1)
        .model_id("generic-indexer")
        .enable_indexer_cache(true)
        .tensor_allocator(allocator_);
  }

  KVCacheShape shape_;
  KVCacheCreateOptions options_;
  std::shared_ptr<RecordingKVTensorAllocator> allocator_;
};

TEST_F(GenericIndexerAllocationTest, VirtualIndexerUsesAllocatorWithoutWrites) {
  options_.enable_vmm_kvcache(true);
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape_, options_);

  ASSERT_EQ(caches.size(), 1U);
  ASSERT_EQ(allocator_->requests.size(), 3U);
  EXPECT_EQ(allocator_->requests[0].role, KVCacheTensorRole::KEY);
  EXPECT_EQ(allocator_->requests[1].role, KVCacheTensorRole::VALUE);
  EXPECT_EQ(allocator_->requests[2].role, KVCacheTensorRole::INDEX);
  EXPECT_EQ(allocator_->requests[2].shape, shape_.index_cache_shape());
  EXPECT_EQ(allocator_->requests[2].dtype, torch::kBFloat16);
  EXPECT_EQ(allocator_->requests[2].device, torch::Device(torch::kCPU));
  const torch::Tensor index_cache = caches[0].get_index_cache();
  EXPECT_EQ(index_cache.data_ptr(), allocator_->tensors[2].data_ptr());
  EXPECT_TRUE(
      torch::equal(index_cache, torch::full_like(allocator_->tensors[2], 7.0)));
}

TEST(KVCacheTest, VirtualHybridBindsLinearStateToAllocator) {
  expect_virtual_hybrid_cache(torch::Device(torch::kCPU));
}

TEST_F(GenericIndexerAllocationTest,
       InjectedNonVirtualIndexerIsZeroInitialized) {
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape_, options_);

  ASSERT_EQ(caches.size(), 1U);
  ASSERT_EQ(allocator_->requests.size(), 3U);
  EXPECT_EQ(allocator_->requests[2].role, KVCacheTensorRole::INDEX);
  const torch::Tensor index_cache = caches[0].get_index_cache();
  EXPECT_EQ(index_cache.data_ptr(), allocator_->tensors[2].data_ptr());
  EXPECT_EQ(index_cache.count_nonzero().item<int64_t>(), 0);
}

TEST_F(GenericIndexerAllocationTest,
       DefaultNonVirtualIndexerIsZeroInitialized) {
  options_.tensor_allocator(nullptr);
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape_, options_);

  ASSERT_EQ(caches.size(), 1U);
  EXPECT_TRUE(allocator_->requests.empty());
  const torch::Tensor index_cache = caches[0].get_index_cache();
  EXPECT_EQ(index_cache.sizes().vec(), shape_.index_cache_shape());
  EXPECT_EQ(index_cache.scalar_type(), torch::kBFloat16);
  EXPECT_EQ(index_cache.count_nonzero().item<int64_t>(), 0);
}
#endif

// Platform page-locked host allocation requires a live device context.
class HostKVCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
#if defined(USE_MLU)
    if (Platform::device_count() < 1) {
      GTEST_SKIP() << "MLU device is required for host KV cache tests.";
    }
#endif
    Device device(/*device_index=*/0);
    device.set_device();
    device.init_device_context();
#if defined(USE_MLU)
    context_tensor_ =
        torch::zeros({1}, torch::TensorOptions().device(device.unwrap()));
#endif
  }

  torch::Tensor context_tensor_;
};

#if defined(USE_NPU)
class NpuKVCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Platform::device_count() < 1) {
      GTEST_SKIP() << "NPU device is required for KV cache tests.";
    }
    Device device(/*device_index=*/0);
    device.set_device();
    device.init_device_context();
  }

  const torch::Device device_{"npu:0"};
};

TEST_F(NpuKVCacheTest, VirtualHybridBindsLinearStateToAllocator) {
  expect_virtual_hybrid_cache(device_);
}

TEST_F(NpuKVCacheTest, VirtualMemoryPreservesSharedIndexerOwnership) {
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(4);
  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa")
      .n_layers(4)
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(8)
      .kv_lora_rank(8)
      .qk_rope_head_dim(4)
      .index_n_heads(1)
      .index_head_dim(4)
      .index_topk(4)
      .indexer_types({"full", "shared", "full", "shared"});
  CacheLayoutOptions layout_options;
  layout_options.block_size = capacity.block_size();
  const ModelCacheLayout layout(model_args, layout_options);
  const KVCacheShape shape(capacity, layout);
  auto allocator = std::make_shared<RecordingKVTensorAllocator>();
  KVCacheCreateOptions options(layout);
  options.device(device_)
      .model_id("virtual-shared-indexer")
      .enable_vmm_kvcache(true)
      .tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  const std::vector<KVCacheTensorRole> expected_roles = {
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::VALUE,
      KVCacheTensorRole::INDEX,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::VALUE,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::VALUE,
      KVCacheTensorRole::INDEX,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::VALUE};
  ASSERT_EQ(allocator->requests.size(), expected_roles.size());
  for (size_t i = 0; i < expected_roles.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(allocator->requests[i].role, expected_roles[i]);
    EXPECT_EQ(allocator->requests[i].device, device_);
    EXPECT_EQ(allocator->requests[i].dtype, torch::kBFloat16);
  }
  EXPECT_EQ(allocator->requests[0].shape, shape.key_cache_shape());
  EXPECT_EQ(allocator->requests[1].shape, shape.value_cache_shape());
  EXPECT_EQ(allocator->requests[2].shape, shape.index_cache_shape());
  ASSERT_EQ(caches.size(), 4U);
  EXPECT_EQ(caches[0].get_cache_tensors().size(), 3U);
  EXPECT_EQ(caches[1].get_cache_tensors().size(), 2U);
  EXPECT_EQ(caches[2].get_cache_tensors().size(), 3U);
  EXPECT_EQ(caches[3].get_cache_tensors().size(), 2U);
  EXPECT_EQ(caches[0].get_k_cache().data_ptr(),
            allocator->tensors[0].data_ptr());
  EXPECT_EQ(caches[0].get_v_cache().data_ptr(),
            allocator->tensors[1].data_ptr());
  EXPECT_EQ(caches[0].get_index_cache().data_ptr(),
            allocator->tensors[2].data_ptr());
  EXPECT_EQ(caches[2].get_index_cache().data_ptr(),
            allocator->tensors[7].data_ptr());
  EXPECT_FALSE(caches[1].get_index_cache().defined());
  EXPECT_FALSE(caches[3].get_index_cache().defined());
  for (size_t i = 0; i < caches.size(); ++i) {
    caches[i].get_k_cache().fill_(static_cast<double>(i + 1));
  }
  for (size_t i = 0; i < caches.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(caches[i].get_k_cache().sum().item<float>(),
              static_cast<float>(caches[i].get_k_cache().numel() * (i + 1)));
    EXPECT_FALSE(caches[i].get_indexer_cache_scale().has_value());
    EXPECT_FALSE(caches[i].empty());
  }
}

TEST_F(NpuKVCacheTest, PlannedPackedMlaPreservesAliasesAndIndexerStorage) {
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .n_layers(2)
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(576)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .index_n_heads(1)
      .index_head_dim(128)
      .index_topk(4)
      .indexer_types({"full", "shared"});
  CacheLayoutOptions layout_options;
  layout_options.block_size = 4;
  layout_options.kv_cache_dtype = "int8";
  layout_options.indexer_cache_dtype = "int8";
  const ModelCacheLayout layout(args, layout_options);
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(layout_options.block_size);
  const KVCacheShape shape(capacity, layout);
  auto allocator = std::make_shared<RecordingKVTensorAllocator>(
      /*fill_index_scale_with_nonzero=*/true);
  KVCacheCreateOptions options(layout);
  options.device(device_).tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 2U);
  ASSERT_EQ(allocator->requests.size(), 4U);
  EXPECT_EQ(allocator->requests[0].role, KVCacheTensorRole::KEY);
  EXPECT_EQ(allocator->requests[0].dtype, torch::kChar);
  EXPECT_EQ(allocator->requests[1].role, KVCacheTensorRole::INDEX);
  EXPECT_EQ(allocator->requests[1].dtype, torch::kChar);
  EXPECT_EQ(allocator->requests[2].role, KVCacheTensorRole::INDEX_SCALE);
  EXPECT_EQ(allocator->requests[2].dtype, torch::kFloat16);
  EXPECT_EQ(allocator->requests[3].role, KVCacheTensorRole::KEY);
  for (const KVCache& cache : caches) {
    EXPECT_EQ(cache.get_k_cache().scalar_type(), torch::kChar);
    EXPECT_EQ(cache.get_k_cache().size(-1), 656);
    EXPECT_EQ(cache.get_k_cache().data_ptr(), cache.get_v_cache().data_ptr());
#ifdef TORCH_HIGHER_THAN_PTA6
    EXPECT_EQ(at_npu::native::get_npu_format(cache.get_k_cache()),
              ACL_FORMAT_ND);
#else
    EXPECT_EQ(
        at_npu::native::NPUNativeFunctions::get_npu_format(cache.get_k_cache()),
        ACL_FORMAT_ND);
#endif
  }
  ASSERT_TRUE(caches[0].get_indexer_cache_scale().has_value());
  EXPECT_EQ(caches[0].get_indexer_cache_scale()->scalar_type(),
            torch::kFloat16);
  EXPECT_EQ(
      caches[0].get_indexer_cache_scale()->count_nonzero().item<int64_t>(), 0);
  EXPECT_FALSE(caches[1].get_index_cache().defined());
  EXPECT_FALSE(caches[1].get_indexer_cache_scale().has_value());
  const int64_t allocated_bytes = caches[0].get_k_cache().nbytes() +
                                  caches[1].get_k_cache().nbytes() +
                                  caches[0].get_index_cache().nbytes() +
                                  caches[0].get_indexer_cache_scale()->nbytes();
  EXPECT_EQ(allocated_bytes,
            capacity.n_blocks() * layout.bytes_per_unit(BlockType::KV));
}

TEST_F(NpuKVCacheTest, PlannedLayoutPreservesNpuTensorDescriptors) {
  bool internal_format_enabled = false;
  {
    pybind11::gil_scoped_acquire gil;
    auto module = pybind11::module_::import("torch_npu");
    auto previous =
        module.attr("_C").attr("_npu_getOption")("ALLOW_INTERNAL_FORMAT");
    internal_format_enabled =
        !previous.is_none() && previous.cast<std::string>() == "enable";
    module.attr("npu").attr("config").attr("allow_internal_format") = true;
  }
  ScopeGuard restore_internal_format([internal_format_enabled]() {
    pybind11::gil_scoped_acquire gil;
    pybind11::module_::import("torch_npu")
        .attr("npu")
        .attr("config")
        .attr("allow_internal_format") = internal_format_enabled;
  });

  ModelArgs args;
  args.model_type("deepseek_v3")
      .n_layers(1)
      .enable_mla(true)
      .kv_lora_rank(16)
      .qk_rope_head_dim(16);
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(16);
  for (const bool enable_prefix_cache : {false, true}) {
    SCOPED_TRACE(enable_prefix_cache);
    PrefixCacheConfigGuard guard(!enable_prefix_cache);
    CacheLayoutOptions layout_options;
    layout_options.block_size = capacity.block_size();
    layout_options.enable_prefix_cache = enable_prefix_cache;
    layout_options.use_npu_nz_layout = enable_prefix_cache;
    const ModelCacheLayout layout(args, layout_options);
    const KVCacheShape shape(capacity, layout);
    KVCacheCreateOptions options(layout);
    options.device(device_);
    KVCache cache(shape, options, /*layer_id=*/0);
    const int64_t expected_format =
        enable_prefix_cache ? ACL_FORMAT_FRACTAL_NZ : ACL_FORMAT_ND;
    for (const auto& tensor : {cache.get_k_cache(), cache.get_v_cache()}) {
#ifdef TORCH_HIGHER_THAN_PTA6
      EXPECT_EQ(at_npu::native::get_npu_format(tensor), expected_format);
#else
      EXPECT_EQ(at_npu::native::NPUNativeFunctions::get_npu_format(tensor),
                expected_format);
#endif
    }
  }
}

TEST_F(NpuKVCacheTest, VirtualMemoryRejectsNpuNzLayout) {
  PrefixCacheConfigGuard prefix_cache_guard(/*enable=*/true);

  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(4);
  ModelArgs model_args;
  model_args.model_type("deepseek_v3")
      .enable_mla(true)
      .kv_lora_rank(8)
      .qk_rope_head_dim(4);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .use_npu_nz_layout(true)
      .enable_vmm_kvcache(true)
      .tensor_allocator(std::make_shared<RecordingKVTensorAllocator>());

  EXPECT_DEATH(create_kv_cache_tensors(shape, options),
               "Virtual memory does not support the NPU NZ KV cache layout");
}

TEST_F(NpuKVCacheTest, InjectedAllocatorOwnsInt8IndexerAndFp16Scale) {
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(4).enable_indexer_cache_quant(true);
  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa")
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(8)
      .kv_lora_rank(8)
      .qk_rope_head_dim(4)
      .index_n_heads(1)
      .index_head_dim(4);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  auto allocator = std::make_shared<RecordingKVTensorAllocator>(
      /*fill_index_scale_with_nonzero=*/true);
  KVCacheCreateOptions options;
  options.device(device_)
      .dtype(torch::kBFloat16)
      .num_layers(2)
      .enable_indexer_cache(true)
      .enable_indexer_cache_quant(true)
      .indexer_cache_enabled_layers({false, true})
      .tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(allocator->requests.size(), 6U);
  EXPECT_EQ(allocator->requests[4].role, KVCacheTensorRole::INDEX);
  EXPECT_EQ(allocator->requests[4].dtype, torch::kChar);
  EXPECT_EQ(allocator->requests[4].shape, shape.index_cache_shape());
  EXPECT_EQ(allocator->requests[5].role, KVCacheTensorRole::INDEX_SCALE);
  EXPECT_EQ(allocator->requests[5].dtype, torch::kFloat16);
  EXPECT_EQ(allocator->requests[5].shape, shape.index_cache_scale_shape());
  ASSERT_EQ(caches.size(), 2U);
  EXPECT_FALSE(caches[0].get_index_cache().defined());
  EXPECT_FALSE(caches[0].get_indexer_cache_scale().has_value());
  EXPECT_EQ(caches[1].get_index_cache().data_ptr(),
            allocator->tensors[4].data_ptr());
  ASSERT_TRUE(caches[1].get_indexer_cache_scale().has_value());
  EXPECT_EQ(caches[1].get_indexer_cache_scale()->data_ptr(),
            allocator->tensors[5].data_ptr());
  EXPECT_EQ(caches[1].get_indexer_cache_scale()->scalar_type(),
            torch::kFloat16);
  EXPECT_EQ(
      caches[1].get_indexer_cache_scale()->count_nonzero().item<int64_t>(), 0);
}

TEST(KVCacheTest, VirtualMemoryRejectsQuantizedIndexerCache) {
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(4).enable_indexer_cache_quant(true);
  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa")
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(8)
      .kv_lora_rank(8)
      .qk_rope_head_dim(4)
      .index_n_heads(1)
      .index_head_dim(4);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .model_id("virtual-quantized-indexer")
      .enable_vmm_kvcache(true)
      .enable_indexer_cache(true)
      .enable_indexer_cache_quant(true)
      .tensor_allocator(std::make_shared<RecordingKVTensorAllocator>());

  std::vector<KVCache> caches;
  EXPECT_DEATH(allocate_kv_caches(caches, shape, options),
               "VirtualMemory does not support quantized indexer cache");
}
#endif

class HostKVCacheConfigTest : public ::testing::Test {
 protected:
  void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

TEST(KVCacheTest, DeepSeekV4FourDimCachesUseDeviceLayout) {
  constexpr int64_t kSwaCount = 10;
  constexpr int64_t kC4Count = 32;
  constexpr int64_t kC128Count = 1;
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kHeadDim = 16;
  constexpr int64_t kIndexHeadDim = 8;

  KVCacheCapacity capacity;
  capacity.block_size(kBlockSize)
      .swa_count(kSwaCount)
      .c4_count(kC4Count)
      .c128_count(kC128Count);

  ModelArgs model_args;
  model_args.model_type("deepseek_v4");
  KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(3)
      .grouped_cache(true)
      .block_size(kBlockSize)
      .head_dim(kHeadDim)
      .index_head_dim(kIndexHeadDim)
      .compress_ratios({1, 4, 128});

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 3u);

  EXPECT_EQ(shape_vec(caches[0].get_swa_cache()),
            dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
  EXPECT_FALSE(caches[0].get_compress_kv_state().defined());

  EXPECT_EQ(shape_vec(caches[1].get_k_cache()),
            dsv4_block_shape(kC4Count, kBlockSize, 1, kHeadDim));
  EXPECT_EQ(shape_vec(caches[1].get_index_cache()),
            dsv4_block_shape(kC4Count, kBlockSize, 1, kIndexHeadDim));
  EXPECT_EQ(shape_vec(caches[1].get_swa_cache()),
            dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
  const std::optional<torch::Tensor> indexer_cache_scale =
      caches[1].get_indexer_cache_scale();
  if (indexer_cache_scale.has_value()) {
    EXPECT_EQ(shape_vec(indexer_cache_scale.value()),
              (std::vector<int64_t>{kC4Count, kBlockSize, 1}));
  }
  EXPECT_EQ(shape_vec(caches[1].get_compress_kv_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, 2 * kHeadDim}));
  EXPECT_EQ(shape_vec(caches[1].get_compress_score_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, 2 * kHeadDim}));
  EXPECT_EQ(shape_vec(caches[1].get_compress_index_kv_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, 2 * kIndexHeadDim}));
  EXPECT_EQ(shape_vec(caches[1].get_compress_index_score_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, 2 * kIndexHeadDim}));
  EXPECT_EQ(shape_vec(caches[2].get_k_cache()),
            dsv4_block_shape(kC128Count, kBlockSize, 1, kHeadDim));
  EXPECT_EQ(shape_vec(caches[2].get_swa_cache()),
            dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
  EXPECT_EQ(shape_vec(caches[2].get_compress_kv_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, kHeadDim}));
  EXPECT_EQ(shape_vec(caches[2].get_compress_score_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, kHeadDim}));

  ExpectTensorGroup(caches[0], KVCacheTensorRole::WINDOW, BlockType::SWA);
  ExpectTensorGroup(caches[1], KVCacheTensorRole::KEY, BlockType::C4);
  ExpectTensorGroup(caches[1], KVCacheTensorRole::INDEX, BlockType::C4);
  ExpectTensorGroup(caches[2], KVCacheTensorRole::KEY, BlockType::C128);
#if defined(USE_MLU)
  // Platform-specific merged compressed-state layout lives in the helper.
  ExpectMluCompressedStateLayout(
      caches, kSwaCount, kBlockSize, kHeadDim, kIndexHeadDim);
#else
  ExpectTensorGroup(caches[1], KVCacheTensorRole::KV_STATE, BlockType::SWA);
  ExpectTensorGroup(caches[2], KVCacheTensorRole::SCORE_STATE, BlockType::SWA);
#endif
}

TEST(KVCacheTest, DeepSeekV4DSparkUsesGroupedSwaCaches) {
  constexpr int64_t kSwaCount = 10;
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kHeadDim = 16;

  KVCacheCapacity capacity;
  capacity.block_size(kBlockSize)
      .swa_count(kSwaCount)
      .c4_count(32)
      .c128_count(1);

  ModelArgs dspark_args;
  dspark_args.model_type("deepseek_v4_dspark");
  const KVCacheShape dspark_shape(capacity, dspark_args, /*world_size=*/1);
  ASSERT_TRUE(dspark_shape.has_grouped_cache_layout());
  EXPECT_FALSE(dspark_shape.has_index_cache_shape());

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(3)
      .grouped_cache(true)
      .enable_indexer_cache(true)
      .block_size(kBlockSize)
      .head_dim(kHeadDim)
      .index_head_dim(8)
      .compress_ratios({1, 1, 1});

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, dspark_shape, options);

  ASSERT_EQ(caches.size(), 3U);
  for (const KVCache& cache : caches) {
    EXPECT_EQ(shape_vec(cache.get_swa_cache()),
              dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
    EXPECT_FALSE(cache.get_k_cache().defined());
    EXPECT_FALSE(cache.get_index_cache().defined());
  }
}

TEST(KVCacheTest, DeepSeekV41TokenGroupsUseAutoIndexCacheDtype) {
  constexpr int64_t kSwaCount = 10;
  constexpr int64_t kC1Count = 8;
  constexpr int64_t kC2Count = 4;
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kHeadDim = 16;
  constexpr int64_t kIndexHeadDim = 8;

  KVCacheCapacity capacity;
  capacity.block_size(kBlockSize)
      .swa_count(kSwaCount)
      .c1_count(kC1Count)
      .c2_count(kC2Count);

  ModelArgs model_args;
  model_args.model_type("deepseek_v41")
      .n_layers(6)
      .head_dim(kHeadDim)
      .index_head_dim(kIndexHeadDim)
      .compress_ratios({0, 0, 2, 2, 1, 1})
      .kv_source_layer_ids({2, 4});
  CacheLayoutOptions layout_options;
  layout_options.block_size = kBlockSize;
  const ModelCacheLayout layout(model_args, layout_options);
  const KVCacheShape shape(capacity, layout);
  ASSERT_TRUE(shape.has_grouped_cache_layout());
  EXPECT_EQ(shape.key_cache_shape(),
            (std::vector<int64_t>{kSwaCount, kC1Count, kC2Count}));

  KVCacheCreateOptions options(layout);
  options.device(torch::Device(torch::kCPU));

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 6u);

  for (const int64_t layer_idx : {0, 1, 3, 5}) {
    SCOPED_TRACE("layer " + std::to_string(layer_idx));
    EXPECT_EQ(shape_vec(caches[layer_idx].get_swa_cache()),
              dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
    EXPECT_FALSE(caches[layer_idx].get_k_cache().defined());
    EXPECT_FALSE(caches[layer_idx].get_index_cache().defined());
    EXPECT_FALSE(caches[layer_idx].get_compress_kv_state().defined());
    EXPECT_FALSE(caches[layer_idx].get_compress_score_state().defined());
  }

  EXPECT_EQ(shape_vec(caches[2].get_k_cache()),
            dsv4_block_shape(kC2Count, kBlockSize, 1, kHeadDim));
  EXPECT_EQ(shape_vec(caches[2].get_index_cache()),
            dsv4_block_shape(kC2Count, kBlockSize, 1, kIndexHeadDim));
  EXPECT_EQ(shape_vec(caches[2].get_swa_cache()),
            dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
  EXPECT_EQ(shape_vec(caches[2].get_compress_kv_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, kHeadDim}));
  EXPECT_EQ(shape_vec(caches[2].get_compress_score_state()),
            (std::vector<int64_t>{kSwaCount, kBlockSize, kHeadDim}));
  EXPECT_EQ(caches[2].get_compress_kv_state().dtype(), torch::kFloat32);
  EXPECT_EQ(caches[2].get_compress_score_state().dtype(), torch::kFloat32);
  const auto index_dtype =
      Platform::is_ascend_a3() ? torch::kInt8 : torch::kBFloat16;
  EXPECT_EQ(caches[2].get_index_cache().dtype(), index_dtype);
  EXPECT_EQ(caches[2].get_k_cache().dtype(), torch::kBFloat16);

  EXPECT_EQ(shape_vec(caches[4].get_k_cache()),
            dsv4_block_shape(kC1Count, kBlockSize, 1, kHeadDim));
  EXPECT_EQ(shape_vec(caches[4].get_index_cache()),
            dsv4_block_shape(kC1Count, kBlockSize, 1, kIndexHeadDim));
  EXPECT_EQ(shape_vec(caches[4].get_swa_cache()),
            dsv4_block_shape(kSwaCount, kBlockSize, 1, kHeadDim));
  EXPECT_FALSE(caches[4].get_compress_kv_state().defined());
  EXPECT_FALSE(caches[4].get_compress_score_state().defined());
  EXPECT_EQ(caches[4].get_index_cache().dtype(), index_dtype);

  ExpectTensorGroup(caches[2], KVCacheTensorRole::WINDOW, BlockType::SWA);
  ExpectTensorGroup(caches[2], KVCacheTensorRole::KEY, BlockType::C2);
  ExpectTensorGroup(caches[2], KVCacheTensorRole::INDEX, BlockType::C2);
  ExpectTensorGroup(caches[2], KVCacheTensorRole::KV_STATE, BlockType::SWA);
  ExpectTensorGroup(caches[2], KVCacheTensorRole::SCORE_STATE, BlockType::SWA);
  ExpectTensorGroup(caches[4], KVCacheTensorRole::KEY, BlockType::C1);
  ExpectTensorGroup(caches[4], KVCacheTensorRole::INDEX, BlockType::C1);
}

TEST(KVCacheTest, DeepSeekV4RowsMatchTensorAllocationsAcrossPools) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(4)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 4, 128, 4});
  CacheLayoutOptions options;
  options.block_size = 128;
  const ModelCacheLayout layout(args, options);
  KVCacheCapacity capacity;
  capacity.block_size(128).swa_count(2).c4_count(5).c128_count(1);
  const KVCacheShape shape(capacity, layout);
  KVCacheCreateOptions storage(layout);
  int64_t allocated_bytes = 0;
  for (int32_t layer = 0; layer < args.n_layers(); ++layer) {
    SCOPED_TRACE(layer);
    auto allocator = std::make_shared<RecordingKVTensorAllocator>();
    storage.tensor_allocator(allocator);
    const auto tensors = create_dsv4_cache_tensors(shape, storage, layer);
    size_t expected = 0;
    for (const auto& row : layout.allocation_rows()) {
      if (!std::binary_search(
              row.layers().begin(), row.layers().end(), layer)) {
        continue;
      }
      ++expected;
      const auto it = std::find_if(
          allocator->requests.begin(),
          allocator->requests.end(),
          [&](const auto& request) { return request.role == row.role(); });
      ASSERT_NE(it, allocator->requests.end()) << row.role().to_string();
      const auto& tensor = allocator->tensors[it - allocator->requests.begin()];
      EXPECT_EQ(tensor.scalar_type(), row.dtype());
      EXPECT_EQ(tensor.sizes().slice(1).vec(), row.shape());
      EXPECT_EQ(tensor.stride(0) * tensor.element_size(),
                row.row_stride_bytes());
      allocated_bytes += tensor.nbytes();
#if defined(USE_MLU)
      for (const auto& view : row.views()) {
        const auto& actual = view.role == KVCacheTensorRole::KV_STATE
                                 ? tensors.compress_kv_state
                             : view.role == KVCacheTensorRole::SCORE_STATE
                                 ? tensors.compress_score_state
                             : view.role == KVCacheTensorRole::INDEX_KV_STATE
                                 ? tensors.compress_index_kv_state
                                 : tensors.compress_index_score_state;
        EXPECT_TRUE(actual.is_alias_of(tensor));
        EXPECT_EQ(actual.storage_offset(), view.offset);
        EXPECT_EQ(actual.size(-1), view.width);
        EXPECT_EQ(actual.strides(), tensor.strides());
      }
#endif
    }
    EXPECT_EQ(allocator->requests.size(), expected);
    EXPECT_EQ(tensors.swa_cache.size(0), capacity.swa_count());
  }
  EXPECT_EQ(allocated_bytes,
            capacity.swa_count() * layout.bytes_per_unit(BlockType::SWA) +
                capacity.c4_count() * layout.bytes_per_unit(BlockType::C4) +
                capacity.c128_count() * layout.bytes_per_unit(BlockType::C128));
}

TEST(KVCacheTest, DeepSeekV41ReindexReadsHistoryWithoutAllocatingIt) {
  ModelArgs args;
  std::vector<int32_t> ratios(40, 1);
  ratios[0] = ratios[1] = 0;
  std::fill(ratios.begin() + 2, ratios.begin() + 20, 2);
  ratios.insert(ratios.end(), {4, 0, 0});
  args.model_type("deepseek_v41")
      .n_layers(40)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios(std::move(ratios))
      .kv_source_layer_ids({20, 2, 14, 2, 8})
      .index_source_layer_ids({36, 24, 8, 2, 14, 20, 24, 32, 28});
  CacheLayoutOptions options;
  options.block_size = 128;
  const ModelCacheLayout layout(args, options);
  EXPECT_EQ(layout.prefix_checkpoint_ratio(), 2);
  EXPECT_EQ(layout.indexer_layers(), (std::vector<int32_t>{2, 8, 14, 20}));
  EXPECT_FALSE(layout.layer(1).kv_source.has_value());
  EXPECT_EQ(layout.layer(13).kv_source, 8);
  EXPECT_EQ(layout.layer(25).kv_source, 20);
  EXPECT_EQ(layout.layer(25).topk_source, 24);
  EXPECT_FALSE(layout.layer(25).reindex);
  EXPECT_EQ(layout.layer(39).topk_source, 36);
  ASSERT_EQ(layout.grouped_partitions().size(), 3u);
  EXPECT_EQ(layout.grouped_partitions()[1]
                .find_component(CacheComponentRole::KEY)
                ->layers,
            (std::vector<int32_t>{20}));
  EXPECT_EQ(layout.grouped_partitions()[2]
                .find_component(CacheComponentRole::KEY)
                ->layers,
            (std::vector<int32_t>{2, 8, 14}));

  KVCacheCapacity capacity;
  capacity.swa_count(2).c1_count(5).c2_count(3);
  const KVCacheShape shape(capacity, layout);
  const auto worker_layout = ModelCacheLayout::for_storage(args, options);
  const KVCacheCreateOptions storage(worker_layout);
  int32_t allocated = 0;
  for (int32_t id = 0; id < args.n_layers(); ++id) {
    const auto tensors = create_dsv4_cache_tensors(shape, storage, id);
    EXPECT_TRUE(tensors.swa_cache.defined());
    EXPECT_EQ(tensors.key_cache.defined(), tensors.index_cache.defined());
    if (tensors.key_cache.defined()) {
      ++allocated;
      EXPECT_EQ(tensors.key_cache.size(0), id == 20 ? 5 : 3);
    }
    if (id == 24 || id == 28 || id == 32 || id == 36) {
      EXPECT_TRUE(layout.layer(id).reindex);
      EXPECT_EQ(layout.layer(id).kv_source, 20);
      EXPECT_FALSE(tensors.key_cache.defined());
    }
  }
  EXPECT_EQ(allocated, 4);
  EXPECT_EQ(args.compress_ratios().size(), 43u);
}

TEST(KVCacheTest, DeepSeekV41IndexScaleMatchesHistoryBudget) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(2)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 2})
      .kv_source_layer_ids({0, 1});
  CacheLayoutOptions options;
  options.block_size = 128;
  options.indexer_cache_dtype = "int8";
  const ModelCacheLayout layout(args, options);
  KVCacheCapacity capacity;
  capacity.block_size(128).swa_count(2).c1_count(4).c2_count(2);
  const KVCacheShape shape(capacity, layout);
  const KVCacheCreateOptions storage(layout);
  ASSERT_EQ(layout.grouped_partitions().size(), 3u);
  for (const auto& partition : layout.grouped_partitions()) {
    if (partition.is_sliding_window()) {
      continue;
    }
    const auto& owners =
        partition.find_component(CacheComponentRole::KEY)->layers;
    ASSERT_EQ(owners.size(), 1u);
    const auto tensors =
        create_dsv4_cache_tensors(shape, storage, owners.front());
    EXPECT_EQ(tensors.index_cache.scalar_type(), torch::kInt8);
    ASSERT_TRUE(tensors.indexer_cache_scale.defined());
    EXPECT_EQ(tensors.indexer_cache_scale.scalar_type(), torch::kFloat16);
    const int64_t bytes = tensors.key_cache.nbytes() +
                          tensors.index_cache.nbytes() +
                          tensors.indexer_cache_scale.nbytes();
    EXPECT_EQ(
        bytes,
        layout.grouped_block_bytes(partition) * tensors.key_cache.size(0));
  }
}

TEST(KVCacheTest, DeepSeekV4MtpKeepsGroupedCacheClassification) {
  KVCacheCapacity capacity;
  capacity.block_size(128).swa_count(10).c4_count(32).c128_count(1);

  ModelArgs mtp_args;
  mtp_args.model_type("deepseek_v4_mtp");
  const KVCacheShape mtp_shape(capacity, mtp_args, /*world_size=*/1);

  EXPECT_TRUE(mtp_shape.has_grouped_cache_layout());
  EXPECT_EQ(mtp_shape.key_cache_shape(), (std::vector<int64_t>{10, 32, 1}));
  EXPECT_FALSE(mtp_shape.has_index_cache_shape());
}

TEST(KVCacheTest, GroupedCacheCapabilitySurvivesProtoRoundTrip) {
  KVCacheCapacity capacity;
  capacity.block_size(128).swa_count(10).c4_count(32).c128_count(1);

  ModelArgs model_args;
  model_args.model_type("deepseek_v4");
  const KVCacheShape original(capacity, model_args, /*world_size=*/1);
  ASSERT_TRUE(original.has_grouped_cache_layout());

  proto::KVCacheShape serialized;
  original.to_proto(&serialized);
  const KVCacheShape restored = KVCacheShape::from_proto(serialized);

  EXPECT_TRUE(restored.has_grouped_cache_layout());
  EXPECT_EQ(restored.key_cache_shape(), original.key_cache_shape());
}

TEST(KVCacheTest, SharedArenaDraftCapabilitySurvivesProtoRoundTrip) {
  KVCacheCapacity capacity;
  capacity.block_size(16)
      .n_blocks(100)
      .shared_slab_count(7)
      .shared_draft_layers(1);
  ModelArgs args;
  args.n_layers(4).n_heads(4).n_kv_heads(2).head_dim(16);
  const KVCacheShape original(capacity, args, /*world_size=*/1);

  proto::KVCacheShape serialized;
  original.to_proto(&serialized);
  const KVCacheShape restored = KVCacheShape::from_proto(serialized);

  EXPECT_EQ(original.shared_slab_count(), 7);
  EXPECT_EQ(serialized.shared_slab_count(), 7);
  EXPECT_EQ(restored.shared_slab_count(), 7);
  EXPECT_EQ(original.shared_draft_layers(), 1);
  EXPECT_EQ(serialized.shared_draft_layers(), 1);
  EXPECT_EQ(restored.shared_draft_layers(), 1);
  EXPECT_EQ(restored.key_cache_shape(), original.key_cache_shape());
  EXPECT_EQ(restored.value_cache_shape(), original.value_cache_shape());
  EXPECT_EQ(restored.key_cache_shape().front(), 100);
}

TEST(KVCacheTest, SharedDraftUsesTargetFinalPagesWithLocalLayerIds) {
  StaticKVLayoutSpec spec;
  spec.num_slots = 8;
  spec.num_slabs = 12;
  spec.full_row_bytes = 16;
  spec.conv_row_bytes = 8;
  spec.ssm_row_bytes = 32;
  spec.dtype = torch::kFloat32;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_layer_ids = {1, 3};
  spec.linear_layer_ids = {0, 2};
  spec.draft_layer_count = 1;
  const auto arena = std::make_shared<StaticKVTensorAllocator>(
      StaticKVLayout(spec), torch::kCPU);
  const auto layout =
      std::shared_ptr<const StaticKVLayout>(arena, &arena->layout());
  const auto full_slots = std::make_shared<LinearStateSlotTable>(
      spec.num_slots, layout->full_layer_count(), torch::kCPU);
  KVCacheCapacity capacity;
  capacity.n_blocks(8).block_size(1);
  ModelArgs args;
  args.n_layers(1).n_heads(1).n_kv_heads(1).head_dim(4);
  const KVCacheShape shape(capacity, args, /*world_size=*/1);
  KVCacheCreateOptions options;
  options.device(torch::kCPU)
      .dtype(torch::kFloat32)
      .num_layers(1)
      .static_layout(layout)
      .shared_draft_cache(true)
      .full_block_slot_table(full_slots)
      .tensor_allocator(create_static_draft_kv_tensor_allocator(arena));
  KVCache draft(shape, options, /*layer_id=*/0);
  EXPECT_TRUE(draft.is_static_shared());
  EXPECT_FALSE(draft.has_request_state());
  EXPECT_EQ(draft.shared_bank_bytes(), layout->bank_bytes());
  full_slots->update({2, 8, 8});
  EXPECT_EQ(draft.physical_row_index(2, KVCacheTensorRole::KEY), 8);
  EXPECT_EQ(draft.physical_row_index(2, KVCacheTensorRole::VALUE), 8);
  EXPECT_EQ(draft.full_block_rows()[2].item<int32_t>(), 8);
  EXPECT_TRUE(draft.get_k_cache().is_alias_of(draft.get_v_cache()));
  EXPECT_NE(draft.get_k_cache()[8].data_ptr(),
            draft.get_v_cache()[8].data_ptr());
}

TEST(KVCacheTest, DraftShapeBorrowsSharedArenaCapabilityAndLogicalCapacity) {
  KVCacheCapacity target_capacity;
  target_capacity.block_size(16)
      .n_blocks(100)
      .shared_slab_count(7)
      .shared_draft_layers(1);
  ModelArgs target_args;
  target_args.n_layers(4).n_heads(4).n_kv_heads(2).head_dim(16);
  const KVCacheShape target(target_capacity, target_args, /*world_size=*/1);
  ModelArgs draft_args;
  draft_args.n_layers(1).n_heads(4).n_kv_heads(2).head_dim(16);

  const KVCacheShape draft =
      build_speculative_draft_kv_cache_shape(target,
                                             KVCacheCapacity{},
                                             draft_args,
                                             /*block_size=*/16,
                                             /*draft_world_size=*/1,
                                             /*kv_cache_dtype=*/"auto",
                                             /*use_npu_nz_layout=*/false);

  EXPECT_EQ(draft.shared_draft_layers(), 1);
  EXPECT_EQ(draft.shared_slab_count(), 0);
  EXPECT_EQ(draft.key_cache_shape(), target.key_cache_shape());
  EXPECT_FALSE(draft.has_conv_cache_shape());
  EXPECT_FALSE(draft.has_ssm_cache_shape());
}

TEST(KVCacheTest, DeepSeekV4KVCacheExposesIndexerScaleThroughSharedContract) {
  DeepSeekV4KVCacheTensors tensors;
  tensors.key_cache = torch::zeros({2, 4, 1, 64});
  tensors.index_cache =
      torch::zeros({2, 4, 1, 32}, torch::TensorOptions().dtype(torch::kInt8));
  tensors.indexer_cache_scale =
      torch::zeros({2, 4, 1}, torch::TensorOptions().dtype(torch::kFloat16));
  tensors.swa_cache = torch::zeros({2, 4, 1, 64});
  KVCache cache(tensors);

  const std::optional<torch::Tensor> cached_scale =
      cache.get_indexer_cache_scale();
  ASSERT_TRUE(cached_scale.has_value());
  EXPECT_EQ(shape_vec(cached_scale.value()), (std::vector<int64_t>{2, 4, 1}));

  const std::vector<KVCacheTensor> cache_tensors = cache.get_cache_tensors();
  ASSERT_EQ(cache_tensors.size(), 4U);
  EXPECT_EQ(cache_tensors[0].role, KVCacheTensorRole::WINDOW);
  EXPECT_EQ(cache_tensors[1].role, KVCacheTensorRole::KEY);
  EXPECT_EQ(cache_tensors[2].role, KVCacheTensorRole::INDEX);
  EXPECT_EQ(cache_tensors[3].role, KVCacheTensorRole::INDEX_SCALE);
  EXPECT_EQ(shape_vec(cache_tensors[3].tensor),
            (std::vector<int64_t>{2, 4, 1}));
}

TEST(KVCacheTest, CacheVariantsNormalizeInvalidIndexerScaleToNullopt) {
  DeepSeekV4KVCacheTensors deepseek_v4_tensors;
  deepseek_v4_tensors.swa_cache = torch::zeros({1, 1, 1, 1});
  KVCache deepseek_v4_cache(deepseek_v4_tensors);
  EXPECT_FALSE(deepseek_v4_cache.get_indexer_cache_scale().has_value());

  const torch::Tensor key_cache = torch::zeros({1, 1, 1, 1});
  const torch::Tensor value_cache = torch::zeros({1, 1, 1, 1});
  const torch::Tensor index_cache = torch::zeros({1, 1, 1, 1});
  const torch::Tensor empty_scale = torch::empty({0});
  KVCache indexed_cache(IndexedKVCacheTensors{
      KVCacheTensors{key_cache, value_cache}, index_cache, empty_scale});
  EXPECT_FALSE(indexed_cache.get_indexer_cache_scale().has_value());
}

TEST(KVCacheTest, KVCacheShapeRoundTripsIndexCacheScaleShape) {
  proto::KVCacheShape proto_shape;
  proto_shape.add_key_cache_shape(8);
  proto_shape.add_key_cache_shape(16);
  proto_shape.add_key_cache_shape(1);
  proto_shape.add_key_cache_shape(64);
  proto_shape.add_index_cache_shape(8);
  proto_shape.add_index_cache_shape(16);
  proto_shape.add_index_cache_shape(1);
  proto_shape.add_index_cache_shape(32);
  proto_shape.add_index_cache_scale_shape(8);
  proto_shape.add_index_cache_scale_shape(1);
  proto_shape.add_index_cache_scale_shape(16);

  KVCacheShape shape = KVCacheShape::from_proto(proto_shape);
  EXPECT_TRUE(shape.has_index_cache_scale_shape());
  EXPECT_EQ(shape.index_cache_scale_shape(), (std::vector<int64_t>{8, 1, 16}));

  proto::KVCacheShape roundtrip_shape;
  shape.to_proto(&roundtrip_shape);
  EXPECT_EQ(roundtrip_shape.index_cache_scale_shape_size(), 3);
  EXPECT_EQ(roundtrip_shape.index_cache_scale_shape(0), 8);
  EXPECT_EQ(roundtrip_shape.index_cache_scale_shape(1), 1);
  EXPECT_EQ(roundtrip_shape.index_cache_scale_shape(2), 16);
}

TEST(KVCacheTest, IndexerInt8WithoutIndexerDoesNotCreateScaleShape) {
  KVCacheCapacity capacity;
  capacity.n_blocks(8).block_size(16).enable_indexer_cache_quant(true);

  ModelArgs model_args;
  model_args.n_heads(8).n_kv_heads(2).head_dim(64).index_n_heads(0);

  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  EXPECT_FALSE(shape.has_index_cache_shape());
  EXPECT_FALSE(shape.has_index_cache_scale_shape());
}

TEST(KVCacheTest, IndexedKVCacheExposesIndexerCacheScaleTensor) {
  torch::Tensor key_cache = torch::zeros({2, 4, 1, 64});
  torch::Tensor value_cache = torch::zeros({2, 4, 1, 64});
  torch::Tensor index_cache =
      torch::zeros({2, 1, 4, 32}, torch::TensorOptions().dtype(torch::kInt8));
  torch::Tensor index_cache_scale =
      torch::zeros({2, 1, 4}, torch::TensorOptions().dtype(torch::kFloat32));

  KVCache cache(IndexedKVCacheTensors{
      KVCacheTensors{key_cache, value_cache}, index_cache, index_cache_scale});

  const std::optional<torch::Tensor> cached_scale =
      cache.get_indexer_cache_scale();
  ASSERT_TRUE(cached_scale.has_value());
  EXPECT_EQ(shape_vec(cached_scale.value()), (std::vector<int64_t>{2, 1, 4}));

  std::vector<std::vector<int64_t>> shapes = cache.get_shapes();
  ASSERT_EQ(shapes.size(), 4u);
  EXPECT_EQ(shapes[3], (std::vector<int64_t>{2, 1, 4}));

  std::vector<KVCacheTensor> tensors = cache.get_cache_tensors();
  ASSERT_EQ(tensors.size(), 4u);
  EXPECT_EQ(tensors[0].role, KVCacheTensorRole::KEY);
  EXPECT_EQ(tensors[1].role, KVCacheTensorRole::VALUE);
  EXPECT_EQ(tensors[2].role, KVCacheTensorRole::INDEX);
  EXPECT_EQ(tensors[3].role, KVCacheTensorRole::INDEX_SCALE);
  EXPECT_EQ(shape_vec(tensors[3].tensor), (std::vector<int64_t>{2, 1, 4}));
}

TEST(KVCacheTest, IndexedKVCacheExposesQuantizedKvScaleTensors) {
  torch::Tensor key_cache =
      torch::zeros({2, 4, 1, 64}, torch::TensorOptions().dtype(torch::kInt8));
  torch::Tensor value_cache =
      torch::zeros({2, 4, 1, 64}, torch::TensorOptions().dtype(torch::kInt8));
  torch::Tensor index_cache = torch::zeros({2, 1, 4, 32});
  torch::Tensor key_cache_scale =
      torch::zeros({2, 4, 1}, torch::TensorOptions().dtype(torch::kFloat32));
  torch::Tensor value_cache_scale =
      torch::zeros({2, 4, 1}, torch::TensorOptions().dtype(torch::kFloat32));

  KVCache cache(IndexedKVCacheTensors{KVCacheTensors{key_cache, value_cache},
                                      index_cache,
                                      std::nullopt,
                                      key_cache_scale,
                                      value_cache_scale});

  std::optional<torch::Tensor> cached_key_scale = cache.get_k_cache_scale();
  ASSERT_TRUE(cached_key_scale.has_value());
  EXPECT_EQ(shape_vec(cached_key_scale.value()),
            (std::vector<int64_t>{2, 4, 1}));

  std::optional<torch::Tensor> cached_value_scale = cache.get_v_cache_scale();
  ASSERT_TRUE(cached_value_scale.has_value());
  EXPECT_EQ(shape_vec(cached_value_scale.value()),
            (std::vector<int64_t>{2, 4, 1}));
}

#if defined(USE_MLU)
TEST(KVCacheTest, DeepSeekV4UsesInjectedAllocatorForTransferableOwners) {
  KVCacheCapacity capacity;
  capacity.block_size(2).swa_count(3).c4_count(4).c128_count(1);

  ModelArgs model_args;
  model_args.model_type("deepseek_v4");
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  std::shared_ptr<RecordingKVTensorAllocator> allocator =
      std::make_shared<RecordingKVTensorAllocator>();
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(3)
      .grouped_cache(true)
      .block_size(2)
      .head_dim(8)
      .index_head_dim(4)
      .compress_ratios({1, 4, 128})
      .tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  const std::vector<KVCacheTensorRole> expected_roles = {
      KVCacheTensorRole::WINDOW,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::INDEX,
      KVCacheTensorRole::WINDOW,
      KVCacheTensorRole::COMPRESS_STATE,
      KVCacheTensorRole::COMPRESS_INDEX_STATE,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::WINDOW,
      KVCacheTensorRole::COMPRESS_STATE};
  ASSERT_EQ(allocator->requests.size(), expected_roles.size());
  for (size_t i = 0; i < expected_roles.size(); ++i) {
    EXPECT_EQ(allocator->requests[i].role, expected_roles[i]);
  }
}

TEST(KVCacheTest,
     MluQuantizedIndexedKVCacheAllocatesInt8KvAndScalesOnCpuDevice) {
  constexpr int64_t kBlockCount = 8;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kHeadDim = 64;
  constexpr int64_t kIndexHeadDim = 32;
  constexpr int64_t kKvHeadCount = 2;

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);

  ModelArgs model_args;
  model_args.model_type("deepseek_v32")
      .n_heads(8)
      .n_kv_heads(kKvHeadCount)
      .head_dim(kHeadDim)
      .index_n_heads(1)
      .index_head_dim(kIndexHeadDim);

  KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .enable_indexer_cache(true)
      .enable_kv_cache_quant(true);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 1u);
  EXPECT_EQ(caches[0].get_k_cache().scalar_type(), torch::kChar);
  EXPECT_EQ(caches[0].get_v_cache().scalar_type(), torch::kChar);

  std::optional<torch::Tensor> key_cache_scale = caches[0].get_k_cache_scale();
  ASSERT_TRUE(key_cache_scale.has_value());
  EXPECT_EQ(shape_vec(key_cache_scale.value()),
            (std::vector<int64_t>{kBlockCount, kKvHeadCount, kBlockSize}));

  std::optional<torch::Tensor> value_cache_scale =
      caches[0].get_v_cache_scale();
  ASSERT_TRUE(value_cache_scale.has_value());
  EXPECT_EQ(shape_vec(value_cache_scale.value()),
            (std::vector<int64_t>{kBlockCount, kKvHeadCount, kBlockSize}));
}

TEST(KVCacheTest, MluIndexerInt8ScaleShapeMatchesQuantPagedCacheContract) {
  IndexerCacheDtypeConfigGuard config_guard(
      /*indexer_cache_dtype=*/"int8");
  constexpr int64_t kBlockCount = 8;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kHeadDim = 64;
  constexpr int64_t kIndexHeadDim = 32;
  constexpr int64_t kKvHeadCount = 2;

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount)
      .block_size(kBlockSize)
      .enable_indexer_cache_quant(true);

  ModelArgs model_args;
  model_args.model_type("deepseek_v32")
      .n_heads(8)
      .n_kv_heads(kKvHeadCount)
      .head_dim(kHeadDim)
      .index_n_heads(1)
      .index_head_dim(kIndexHeadDim);

  KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  EXPECT_EQ(shape.index_cache_shape(),
            (std::vector<int64_t>{kBlockCount, 1, kBlockSize, kIndexHeadDim}));
  ASSERT_TRUE(shape.has_index_cache_scale_shape());
  EXPECT_EQ(shape.index_cache_scale_shape(),
            (std::vector<int64_t>{kBlockCount, 1, kBlockSize}));
}

TEST(KVCacheTest, IndexerInt8ShapeUsesCapacityDecisionWhenGlobalIsAuto) {
  IndexerCacheDtypeConfigGuard config_guard(
      /*indexer_cache_dtype=*/"auto");
  ModelArgs model_args;
  model_args.model_type("deepseek_v32")
      .n_layers(1)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(64)
      .index_n_heads(1)
      .index_head_dim(32);

  KVCacheEstimateOptions options;
  options.dtype = torch::kBFloat16;
  options.indexer_cache_dtype = "int8";
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 16;
  options.n_local_kv_heads = 2;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  EXPECT_TRUE(capacity.enable_indexer_cache_quant());
  EXPECT_TRUE(shape.has_index_cache_scale_shape());
}

TEST(KVCacheTest, IndexerAutoShapeUsesCapacityDecisionWhenGlobalIsInt8) {
  IndexerCacheDtypeConfigGuard config_guard(
      /*indexer_cache_dtype=*/"int8");
  ModelArgs model_args;
  model_args.model_type("deepseek_v32")
      .n_layers(1)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(64)
      .index_n_heads(1)
      .index_head_dim(32);

  KVCacheEstimateOptions options;
  options.dtype = torch::kBFloat16;
  options.indexer_cache_dtype = "auto";
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 16;
  options.n_local_kv_heads = 2;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  EXPECT_FALSE(capacity.enable_indexer_cache_quant());
  EXPECT_FALSE(shape.has_index_cache_scale_shape());
}

TEST(KVCacheTest, MluIndexerAutoUsesDefaultCacheShapeWithoutScale) {
  IndexerCacheDtypeConfigGuard config_guard(
      /*indexer_cache_dtype=*/"auto");
  constexpr int64_t kBlockCount = 8;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kHeadDim = 64;
  constexpr int64_t kIndexHeadDim = 32;
  constexpr int64_t kKvHeadCount = 2;

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);

  ModelArgs model_args;
  model_args.model_type("deepseek_v32")
      .n_heads(8)
      .n_kv_heads(kKvHeadCount)
      .head_dim(kHeadDim)
      .index_n_heads(1)
      .index_head_dim(kIndexHeadDim);

  KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  EXPECT_EQ(shape.index_cache_shape(),
            (std::vector<int64_t>{kBlockCount, 1, kBlockSize, kIndexHeadDim}));
  EXPECT_FALSE(shape.has_index_cache_scale_shape());

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .enable_indexer_cache(true);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 1U);
  EXPECT_EQ(caches[0].get_index_cache().scalar_type(), torch::kBFloat16);
  EXPECT_FALSE(caches[0].get_indexer_cache_scale().has_value());
}

TEST(KVCacheTest, MluSharedDsaLayersAllocateOnlyMlaCache) {
  constexpr int64_t kBlockCount = 8;
  constexpr int64_t kBlockSize = 16;

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);

  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa")
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(64)
      .kv_lora_rank(64)
      .qk_rope_head_dim(16)
      .index_n_heads(1)
      .index_head_dim(32);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(4)
      .enable_indexer_cache(true)
      .indexer_cache_enabled_layers(
          std::vector<bool>{true, false, false, true});

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  ASSERT_EQ(caches.size(), 4U);
  EXPECT_TRUE(caches[0].get_index_cache().defined());
  EXPECT_FALSE(caches[1].get_index_cache().defined());
  EXPECT_FALSE(caches[2].get_index_cache().defined());
  EXPECT_TRUE(caches[3].get_index_cache().defined());
  for (const KVCache& cache : caches) {
    EXPECT_TRUE(cache.get_k_cache().defined());
    EXPECT_FALSE(cache.get_v_cache().defined());
    EXPECT_FALSE(cache.empty());
  }
}

TEST(KVCacheTest, MluMixedDsaLayersUseInjectedAllocatorForActualRoles) {
  constexpr int64_t kBlockCount = 2;
  constexpr int64_t kBlockSize = 4;

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount)
      .block_size(kBlockSize)
      .enable_indexer_cache_quant(true);

  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa")
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(8)
      .kv_lora_rank(8)
      .qk_rope_head_dim(4)
      .index_n_heads(1)
      .index_head_dim(4);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  auto allocator = std::make_shared<RecordingKVTensorAllocator>();
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(4)
      .enable_indexer_cache(true)
      .enable_indexer_cache_quant(true)
      .indexer_cache_enabled_layers({true, false, true, false})
      .tensor_allocator(allocator);

  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);

  const std::vector<KVCacheTensorRole> expected_roles = {
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::INDEX,
      KVCacheTensorRole::INDEX_SCALE,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::INDEX,
      KVCacheTensorRole::INDEX_SCALE,
      KVCacheTensorRole::KEY};
  ASSERT_EQ(allocator->requests.size(), expected_roles.size());
  for (size_t i = 0; i < expected_roles.size(); ++i) {
    EXPECT_EQ(allocator->requests[i].role, expected_roles[i]);
    EXPECT_EQ(allocator->requests[i].device, torch::Device(torch::kCPU));
  }
  EXPECT_EQ(allocator->requests[1].dtype, torch::kChar);
  EXPECT_EQ(allocator->requests[2].dtype, torch::kFloat32);
  EXPECT_EQ(allocator->requests[2].shape, shape.index_cache_scale_shape());

  ASSERT_EQ(caches.size(), 4U);
  EXPECT_EQ(caches[0].get_cache_tensors().size(), 3U);
  EXPECT_EQ(caches[1].get_cache_tensors().size(), 1U);
  EXPECT_EQ(caches[2].get_cache_tensors().size(), 3U);
  EXPECT_EQ(caches[3].get_cache_tensors().size(), 1U);
  EXPECT_FALSE(caches[1].get_index_cache().defined());
  EXPECT_FALSE(caches[3].get_indexer_cache_scale().has_value());
}

#endif

TEST(HostCacheCapacityTest, FlatAndHybridPoolsUseIndependentCapacities) {
  KVCacheCapacity capacity;
  capacity.n_blocks(20);
  auto flat =
      build_host_cache_block_counts(capacity, /*host_blocks_factor=*/2.0);
  ASSERT_EQ(flat.size(), 1u);
  EXPECT_EQ(flat.at(BlockType::KV), 40u);
  capacity.num_linear_state_blocks(3);
  auto hybrid =
      build_host_cache_block_counts(capacity, /*host_blocks_factor=*/2.0);
  ASSERT_EQ(hybrid.size(), 2u);
  EXPECT_EQ(hybrid.at(BlockType::KV), 40u);
  EXPECT_EQ(hybrid.at(BlockType::LINEAR), 6u);
}

TEST(HostCacheCapacityTest, GroupedSwaSnapshotsFollowC128Checkpoints) {
  KVCacheCapacity capacity;
  capacity.n_blocks(20)
      .swa_count(20)
      .c4_count(8)
      .c128_count(3)
      .num_linear_state_blocks(2);
  auto counts =
      build_host_cache_block_counts(capacity, /*host_blocks_factor=*/2.0);
  EXPECT_EQ(counts.count(BlockType::KV), 0u);
  EXPECT_EQ(counts.at(BlockType::SWA), 6u);
  EXPECT_EQ(counts.at(BlockType::C128), 6u);
  EXPECT_EQ(counts.at(BlockType::C4), 16u);
  EXPECT_EQ(counts.at(BlockType::LINEAR), 4u);
}

TEST(HostCacheCapacityTest, MultiPageWindowFollowsTheOnlyHistory) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(2)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(129)
      .compress_ratios({1, 4});
  CacheLayoutOptions options;
  options.block_size = 128;
  auto layout = std::make_shared<ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.model_layout(layout).block_size(128).swa_count(17).c4_count(5);
  const auto counts = build_host_cache_block_counts(capacity, 1.5);
  EXPECT_EQ(counts.at(BlockType::C4), 7u);
  EXPECT_EQ(counts.at(BlockType::SWA), 14u);
  KVCacheCreateOptions create(*layout);
  create.host_blocks_factor(1.5).tensor_allocator(
      std::make_shared<RecordingKVTensorAllocator>());
  KVCache window(KVCacheShape(capacity, *layout), create, BlockType::SWA, 2);
  EXPECT_EQ(window.get_swa_cache().size(0), counts.at(BlockType::SWA));
}

TEST(HostCacheCapacityTest, SourceCheckpointsShareWindowAndAccumulatorSlots) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(5)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({0, 2, 2, 1, 1})
      .kv_source_layer_ids({1, 3})
      .index_source_layer_ids({1, 2, 3})
      .enable_swa_bounded_replay(true);
  CacheLayoutOptions options;
  options.block_size = 128;
  options.indexer_cache_dtype = "int8";
  auto layout = std::make_shared<ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.model_layout(layout)
      .block_size(128)
      .swa_count(7)
      .c1_count(10)
      .c2_count(5);
  const auto counts = build_host_cache_block_counts(capacity, 1.5);
  ASSERT_EQ(counts.size(), 3u);
  EXPECT_EQ(counts.at(BlockType::C1), 15u);
  EXPECT_EQ(counts.at(BlockType::C2), 7u);
  EXPECT_EQ(counts.at(BlockType::SWA), 7u);

  const KVCacheShape shape(capacity, *layout);
  KVCacheCreateOptions create(*layout);
  create.host_blocks_factor(1.5).tensor_allocator(
      std::make_shared<RecordingKVTensorAllocator>());
  for (const auto type : {BlockType::C1, BlockType::C2}) {
    KVCache cache(shape, create, type, 1);
    const auto tensors = cache.get_block_type_tensors(type);
    EXPECT_EQ(tensors.at(KVCacheTensorRole::KEY).size(0), counts.at(type));
    EXPECT_EQ(tensors.at(KVCacheTensorRole::INDEX).scalar_type(), torch::kChar);
    EXPECT_EQ(tensors.at(KVCacheTensorRole::INDEX_SCALE).scalar_type(),
              torch::kFloat16);
    EXPECT_TRUE(cache.get_block_type_tensors(BlockType::C4).empty());
  }
  KVCache window(
      shape, create, BlockType::SWA, *create.decoder_swa_start_layer());
  const auto tensors = window.get_block_type_tensors(BlockType::SWA);
  EXPECT_EQ(tensors.at(KVCacheTensorRole::SWA).size(1), 3);
  for (const auto role :
       {KVCacheTensorRole::KV_STATE, KVCacheTensorRole::SCORE_STATE}) {
    // The reindexing layer reuses the source. It owns no accumulator.
    EXPECT_EQ(tensors.at(role).size(0), counts.at(BlockType::SWA));
    EXPECT_EQ(tensors.at(role).size(1), 1);
    EXPECT_EQ(tensors.at(role).scalar_type(), torch::kFloat32);
  }
}

TEST_F(HostKVCacheTest, HostKVCacheNormalLayoutAddsLayerDim) {
  constexpr int64_t kNumBlocks = 16;
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kHeadDim = 64;
  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kLayerCount = 5;
  constexpr double kHostFactor = 2.0;

  KVCacheCapacity capacity;
  capacity.n_blocks(kNumBlocks).block_size(kBlockSize);

  ModelArgs model_args;
  model_args.model_type("qwen");
  model_args.n_kv_heads(kNumHeads);
  model_args.head_dim(kHeadDim);
  KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  ASSERT_TRUE(shape.has_key_cache_shape());

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayerCount)
      .host_blocks_factor(kHostFactor);

  KVCache host_cache(shape, options, BlockType::KV, kLayerCount);

  const BlockTypeTensorMap tensors =
      host_cache.get_block_type_tensors(BlockType::KV);
  ASSERT_TRUE(tensors.count(KVCacheTensorRole::KEY) > 0);

  const std::vector<int64_t> base_key_shape = shape.key_cache_shape();
  const torch::Tensor& host_key = tensors.at(KVCacheTensorRole::KEY);
  EXPECT_TRUE(host_key.is_contiguous());
  EXPECT_EQ(host_key.device().type(), torch::kCPU);
  // host shape == [scaled_blocks, layer_count, ...per_block_dims]
  ASSERT_EQ(host_key.dim(), static_cast<int64_t>(base_key_shape.size()) + 1);
  EXPECT_EQ(host_key.size(0),
            scale_host_block_count(base_key_shape[0], kHostFactor));
  EXPECT_EQ(host_key.size(1), kLayerCount);
  for (size_t i = 1; i < base_key_shape.size(); ++i) {
    EXPECT_EQ(host_key.size(static_cast<int64_t>(i) + 1), base_key_shape[i]);
  }
}

TEST_F(HostKVCacheTest, HostKVCacheDeepSeekV4PerBlockType) {
  constexpr int64_t kSwaCount = 10;
  constexpr int64_t kC4Count = 32;
  constexpr int64_t kC128Count = 4;
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kHeadDim = 16;
  constexpr int64_t kIndexHeadDim = 8;
  constexpr double kHostFactor = 3.0;

  KVCacheCapacity capacity;
  capacity.block_size(kBlockSize)
      .swa_count(kSwaCount)
      .c4_count(kC4Count)
      .c128_count(kC128Count);

  ModelArgs model_args;
  model_args.model_type("deepseek_v4");
  KVCacheShape shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(3)
      .grouped_cache(true)
      .block_size(kBlockSize)
      .head_dim(kHeadDim)
      .index_head_dim(kIndexHeadDim)
      .compress_ratios({1, 4, 128})
      .host_blocks_factor(kHostFactor);

  // SWA host cache: 1 layer in this 3-layer config (compress_ratio == 1).
  KVCache swa_host(shape, options, BlockType::SWA, /*layer_count=*/1);
  const BlockTypeTensorMap swa_tensors =
      swa_host.get_block_type_tensors(BlockType::SWA);
  ASSERT_TRUE(swa_tensors.count(KVCacheTensorRole::SWA) > 0);
  const torch::Tensor& swa = swa_tensors.at(KVCacheTensorRole::SWA);
  EXPECT_TRUE(swa.is_contiguous());
  EXPECT_EQ(swa.size(0), scale_host_block_count(kC128Count, kHostFactor));
  EXPECT_EQ(swa.size(1), 1);

  // C4 host cache: key + index, index uses the DSV4 index dtype.
  KVCache c4_host(shape, options, BlockType::C4, /*layer_count=*/1);
  const BlockTypeTensorMap c4_tensors =
      c4_host.get_block_type_tensors(BlockType::C4);
  ASSERT_TRUE(c4_tensors.count(KVCacheTensorRole::KEY) > 0);
  ASSERT_TRUE(c4_tensors.count(KVCacheTensorRole::INDEX) > 0);
  EXPECT_EQ(c4_tensors.at(KVCacheTensorRole::KEY).size(0),
            scale_host_block_count(kC4Count, kHostFactor));
  EXPECT_EQ(c4_tensors.at(KVCacheTensorRole::INDEX).scalar_type(),
            get_dsv4_cache_policy(options.dtype()).index_dtype);

  // C128 host cache: key only (no index).
  KVCache c128_host(shape, options, BlockType::C128, /*layer_count=*/1);
  const BlockTypeTensorMap c128_tensors =
      c128_host.get_block_type_tensors(BlockType::C128);
  ASSERT_TRUE(c128_tensors.count(KVCacheTensorRole::KEY) > 0);
  EXPECT_TRUE(c128_tensors.count(KVCacheTensorRole::INDEX) == 0);
  EXPECT_EQ(c128_tensors.at(KVCacheTensorRole::KEY).size(0),
            scale_host_block_count(kC128Count, kHostFactor));
}

TEST_F(HostKVCacheTest, HostLinearKPoolOnlyPreservesTailRoleAndAllowsStore) {
  ModelArgs args;
  args.model_type("glm5_next")
      .n_layers(1)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(16)
      .index_kpool(4)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true);
  KVCacheEstimateOptions estimate_options;
  estimate_options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  estimate_options.cache_size_in_bytes = 1024 * 1024;
  estimate_options.block_size = 16;
  estimate_options.n_local_kv_heads = 1;
  estimate_options.max_seqs_per_batch = 3;
  estimate_options.num_speculative_tokens = 5;
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(args, estimate_options);
  const KVCacheShape shape(capacity, args, 1);
  ASSERT_TRUE(shape.has_kpool_tail_shape());
  ASSERT_FALSE(shape.has_conv_cache_shape() || shape.has_ssm_cache_shape());

  constexpr int64_t kLayerCount = 2;
  constexpr double kHostFactor = 2.0;
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .num_layers(kLayerCount)
      .host_blocks_factor(kHostFactor);

  const KVCache host_cache(shape, options, BlockType::LINEAR, kLayerCount);

  const BlockTypeTensorMap tensors =
      host_cache.get_block_type_tensors(BlockType::LINEAR);
  ASSERT_EQ(tensors.size(), 1U);
  ASSERT_TRUE(tensors.count(KVCacheTensorRole::KPOOL_TAIL) > 0);
  const torch::Tensor& tail = tensors.at(KVCacheTensorRole::KPOOL_TAIL);
  EXPECT_TRUE(tail.is_contiguous());
  EXPECT_EQ(tail.device().type(), torch::kCPU);
  EXPECT_EQ(tail.scalar_type(), torch::kBFloat16);
  const std::vector<int64_t>& device_tail_shape = shape.kpool_tail_shape();
  ASSERT_EQ(tail.dim(), static_cast<int64_t>(device_tail_shape.size()) + 1);
  EXPECT_EQ(tail.size(0),
            scale_host_block_count(device_tail_shape[0], kHostFactor));
  EXPECT_EQ(tail.size(1), kLayerCount);
  for (size_t i = 1; i < device_tail_shape.size(); ++i) {
    EXPECT_EQ(tail.size(static_cast<int64_t>(i) + 1), device_tail_shape[i]);
  }

  HostCacheValidationOptions validation;
  validation.host_blocks_factor = 2.0;
  validation.device_block_count = 128;
  validation.supports_host_kv_offload = true;
  validation.enable_kvcache_store = true;
  validation.has_kpool_tail_shape = true;
  validation.model_type = "glm5_next";
  EXPECT_FALSE(validate_host_cache_options(validation).has_value());
  validation.enable_kvcache_store = false;
  EXPECT_FALSE(validate_host_cache_options(validation).has_value());
}

TEST_F(HostKVCacheConfigTest, AcceptsQuantizedIndexerCache) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.indexer_cache_dtype = "int8";

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

TEST_F(HostKVCacheConfigTest, AcceptsDisaggregatedPrefillInstance) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

TEST_F(HostKVCacheConfigTest, AcceptsKVCacheStore) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_kvcache_store = true;

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

TEST_F(HostKVCacheConfigTest, AcceptsKVCacheStoreOnDisaggregatedDecode) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_disagg_pd = true;
  options.enable_kvcache_store = true;
  options.enable_prefix_cache = false;
  options.instance_role = InstanceRole::DECODE;

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

TEST_F(HostKVCacheConfigTest,
       RejectsKVCacheStoreOnDisaggregatedLinearDecodeWithoutPrefixCache) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_disagg_pd = true;
  options.enable_kvcache_store = true;
  options.enable_prefix_cache = false;
  options.instance_role = InstanceRole::DECODE;
  options.has_conv_cache_shape = true;
  options.has_ssm_cache_shape = true;

  const std::optional<std::string> error = validate_host_cache_options(options);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("prefix caching is disabled"), std::string::npos);
}

TEST_F(HostKVCacheConfigTest,
       RejectsDisabledPrefixCacheOnDisaggregatedDecodeWithoutStore) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_disagg_pd = true;
  options.enable_prefix_cache = false;
  options.instance_role = InstanceRole::DECODE;

  const std::optional<std::string> error = validate_host_cache_options(options);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("prefix caching is disabled"), std::string::npos);
}

TEST_F(HostKVCacheConfigTest,
       RejectsDisabledPrefixCacheOutsideDisaggregatedDecode) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_kvcache_store = true;
  options.enable_prefix_cache = false;

  const std::optional<std::string> error = validate_host_cache_options(options);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("prefix caching is disabled"), std::string::npos);
}

TEST_F(HostKVCacheConfigTest, AcceptsDisaggregatedDecodeInstance) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::DECODE;

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

TEST_F(HostKVCacheConfigTest, RejectsQuantizedKVCache) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.kv_cache_dtype = "int8";

  const std::optional<std::string> error = validate_host_cache_options(options);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("--kv_cache_dtype=auto"), std::string::npos);
}

TEST_F(HostKVCacheConfigTest, RejectsUnsupportedGroupedCacheLayout) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_kvcache_store = true;
  options.has_grouped_cache_layout = true;
  options.model_type = "unknown_grouped_model";

  const std::optional<std::string> error = validate_host_cache_options(options);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("grouped cache layout"), std::string::npos);
}

TEST_F(HostKVCacheConfigTest, AcceptsSupportedGroupedCacheLayout) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_kvcache_store = true;
  options.has_grouped_cache_layout = true;
  options.supports_grouped_cache_offload = true;
  options.model_type = "deepseek_v4";

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

#if !defined(USE_NPU)
TEST(KVCacheTest, HostLinearCacheUsesCommittedCheckpointShape) {
  KVCacheCapacity capacity;
  capacity.n_blocks(8)
      .block_size(16)
      .num_linear_state_blocks(4)
      .linear_conv_state_len(5)
      .linear_ssm_checkpoint_stride(3);
  ModelArgs model_args;
  model_args.model_type("qwen3_5_text")
      .n_layers(1)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(4)
      .full_attention_interval(2)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(2)
      .linear_value_head_dim(2);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .ssm_dtype(torch::kFloat32)
      .block_size(16)
      .host_blocks_factor(2.0);

  const int32_t old_chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(32);
  KVCache host_cache(shape, options, BlockType::LINEAR, /*layer_count=*/2);
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(
      old_chunk_size);
  const torch::Tensor conv = host_cache.get_conv_cache();
  const torch::Tensor ssm = host_cache.get_ssm_cache();

  ASSERT_TRUE(conv.is_contiguous());
  ASSERT_TRUE(ssm.is_contiguous());
  EXPECT_EQ(conv.size(0), 8);
  EXPECT_EQ(conv.size(1), 2);
#if defined(USE_MUSA)
  EXPECT_EQ(conv.size(3), 3);
#else
  EXPECT_EQ(conv.size(2), 3);
#endif
  EXPECT_EQ(ssm.size(0), 8);
  EXPECT_EQ(ssm.size(1), 2);
  EXPECT_EQ(ssm.size(2), 1);
}
#endif

TEST_F(HostKVCacheConfigTest, AcceptsLinearAttentionCachesForAnyModel) {
  for (const std::string& model_type :
       {"qwen3_5", "glm5_next", "unknown_linear_model"}) {
    HostCacheValidationOptions options;
    options.host_blocks_factor = 2.0;
    options.device_block_count = 128;
    options.supports_host_kv_offload = true;
    options.has_conv_cache_shape = true;
    options.has_ssm_cache_shape = true;
    options.model_type = model_type;

    EXPECT_FALSE(validate_host_cache_options(options).has_value())
        << model_type;
  }
}

TEST_F(HostKVCacheConfigTest, AcceptsLinearAttentionKVCacheStore) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.enable_kvcache_store = true;
  options.has_conv_cache_shape = true;
  options.has_ssm_cache_shape = true;
  options.model_type = "qwen3_5";

  EXPECT_FALSE(validate_host_cache_options(options).has_value());
}

#if defined(USE_NPU)
TEST_F(HostKVCacheConfigTest, SplitIndexerUsesSelectedNzFormat) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.requires_indexer_row_folding = true;
  options.model_type = "deepseek_v3";
  for (const bool use_nz : {false, true}) {
    SCOPED_TRACE(use_nz);
    PrefixCacheConfigGuard guard(!use_nz);
    options.use_npu_nz_layout = use_nz;
    const std::optional<std::string> error =
        validate_host_cache_options(options);
    EXPECT_EQ(error.has_value(), use_nz);
    if (error.has_value()) {
      EXPECT_NE(error->find("split indexer host offload requires ND"),
                std::string::npos);
    }
  }
}
#endif

TEST_F(HostKVCacheConfigTest, RejectsPartialLinearAttentionCache) {
  HostCacheValidationOptions options;
  options.host_blocks_factor = 2.0;
  options.device_block_count = 128;
  options.supports_host_kv_offload = true;
  options.has_conv_cache_shape = true;
  options.model_type = "qwen3_5";

  const std::optional<std::string> error = validate_host_cache_options(options);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("requires both conv and SSM"), std::string::npos);
}

TEST(KVCacheTest, KPoolShapeRoundTripKeepsRequestTailSeparateFromPages) {
  ModelArgs args;
  args.model_type("glm5_next")
      .n_layers(1)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(16)
      .index_kpool(4)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true);
  KVCacheEstimateOptions options;
  options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 16;
  options.n_local_kv_heads = 1;
  options.max_seqs_per_batch = 3;
  options.num_speculative_tokens = 5;
  const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
  const KVCacheShape shape(capacity, args, 1);
  proto::KVCacheShape proto_shape;
  shape.to_proto(&proto_shape);
  const KVCacheShape restored = KVCacheShape::from_proto(proto_shape);
  EXPECT_EQ(restored.kpool_layout(), KPoolCacheLayout::COMPRESSED_WITH_TAIL);
  const int64_t expected_tail_len = Platform::is_npu() ? 9 : 16;
  EXPECT_EQ(restored.kpool_tail_shape(),
            (std::vector<int64_t>{
                capacity.num_linear_state_blocks(), 2, expected_tail_len, 16}));
  ASSERT_TRUE(restored.has_index_cache_shape());
  EXPECT_EQ(restored.index_cache_shape().front(), capacity.n_blocks());
  EXPECT_NE(capacity.num_linear_state_blocks(), capacity.n_blocks());
  const auto& layout = *capacity.model_layout();
  const auto* tail = layout.find_standard_row(KVCacheTensorRole::KPOOL_TAIL);
  ASSERT_NE(tail, nullptr);
  EXPECT_EQ(tail->pool(), BlockType::LINEAR);
  const auto buffer =
      torch::empty(restored.kpool_tail_shape(), torch::kBFloat16);
  EXPECT_EQ(buffer.nbytes(), capacity.linear_cache_size_in_bytes());
  EXPECT_EQ(buffer.nbytes(),
            capacity.num_linear_state_blocks() *
                layout.bytes_per_unit(BlockType::LINEAR));
#if !defined(USE_NPU)
  KVCacheCreateOptions create_options;
  create_options.enable_indexer_cache(true).dtype(torch::kBFloat16);
  KVCache cache(restored, create_options, 0);
  EXPECT_EQ(cache.get_kpool_tail().sizes().vec(), restored.kpool_tail_shape());
  EXPECT_EQ(cache.get_index_cache().numel(), capacity.n_blocks() * 4 * 16);
  ExpectTensorGroup(cache, KVCacheTensorRole::INDEX, BlockType::KV);
  ExpectTensorGroup(cache, KVCacheTensorRole::KPOOL_TAIL, BlockType::LINEAR);
  EXPECT_EQ(cache.get_block_type_tensors(BlockType::LINEAR).size(), 1);
  int64_t allocated_bytes = 0;
  for (const KVCacheTensor& tensor : cache.get_cache_tensors()) {
    allocated_bytes += tensor.tensor.numel() * tensor.tensor.element_size();
  }
  EXPECT_EQ(allocated_bytes,
            capacity.n_blocks() * 1152 + capacity.num_linear_state_blocks() *
                                             2 * expected_tail_len * 16 *
                                             sizeof(uint16_t));
  EXPECT_LE(allocated_bytes, options.cache_size_in_bytes);

  EXPECT_EQ(cache.get_shapes().back(), restored.kpool_tail_shape());
#endif

  args.index_kpool_always_select_tail(false);
  options.kpool_layout = KPoolCacheLayout::PACKED;
  const KVCacheCapacity packed = estimate_kv_cache_capacity(args, options);
  const KVCacheShape packed_shape(packed, args, 1);
  EXPECT_FALSE(packed_shape.has_kpool_tail_shape());
  EXPECT_EQ(packed.index_slot_size(), 66);
  EXPECT_EQ(packed_shape.index_cache_shape().back(), 33);
}

#if defined(USE_MLU)
TEST(KVCacheTest, SharedKPoolBudgetCoversBothModelsWithoutDoubleCounting) {
  ModelArgs target_args;
  target_args.n_layers(2)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(32)
      .index_kpool(4)
      .index_kpool_compress(true);
  KVCacheEstimateOptions options;
  options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  options.cache_size_in_bytes = 64 * 1024;
  options.block_size = 32;
  options.n_local_kv_heads = 1;
  options.max_seqs_per_batch = 2;
  options.num_speculative_tokens = 5;
  KVCacheEstimateOptions draft_options = options;
  draft_options.num_speculative_tokens = 0;

  for (const int32_t nextn_layers : {0, 1}) {
    for (const int32_t draft_kpool : {4, 32}) {
      draft_options.max_seqs_per_batch = draft_kpool == 4 ? 3 : 1;
      SCOPED_TRACE(::testing::Message()
                   << "nextn_layers=" << nextn_layers
                   << ", draft_kpool=" << draft_kpool
                   << ", draft_max_seqs=" << draft_options.max_seqs_per_batch);
      target_args.num_nextn_predict_layers(nextn_layers);
      ModelArgs draft_args = target_args;
      draft_args.n_layers(1).index_head_dim(64).index_kpool(draft_kpool);
      const KVCacheCapacity target_cap =
          estimate_kv_cache_capacity(target_args, options);
      const KVCacheCapacity draft_cap =
          estimate_kv_cache_capacity(draft_args, draft_options);
      ASSERT_NE(target_cap.num_linear_state_blocks(),
                draft_cap.num_linear_state_blocks());
      const KVCacheCapacity plan =
          plan_shared_kpool(target_cap, draft_cap, draft_args);
      const int64_t budget = std::min(target_cap.cache_size_in_bytes(),
                                      draft_cap.cache_size_in_bytes());
      const auto measure = [&](const KVCacheCapacity& target_capacity) {
        const KVCacheShape target_shape(
            target_capacity, target_args, /*world_size=*/1);
        const KVCacheShape draft_shape =
            build_speculative_draft_kv_cache_shape(target_shape,
                                                   draft_cap,
                                                   draft_args,
                                                   options.block_size,
                                                   /*draft_world_size=*/1,
                                                   draft_options.kv_cache_dtype,
                                                   /*use_npu_nz_layout=*/false);
        int64_t total_bytes = 0;
        KVCacheCreateOptions create_options;
        create_options.enable_indexer_cache(true).dtype(torch::kBFloat16);
        for (int32_t layer_id = 0; layer_id < target_args.n_layers();
             ++layer_id) {
          KVCache cache(target_shape, create_options, layer_id);
          for (const KVCacheTensor& tensor : cache.get_cache_tensors()) {
            total_bytes += tensor.tensor.nbytes();
          }
        }
        KVCache draft_cache(draft_shape, create_options, /*layer_id=*/0);
        for (const KVCacheTensor& tensor : draft_cache.get_cache_tensors()) {
          total_bytes += tensor.tensor.nbytes();
        }
        return total_bytes;
      };
      EXPECT_LE(measure(plan), budget);
      KVCacheCapacity over_target = plan;
      over_target.n_blocks(plan.n_blocks() + 1);
      EXPECT_GT(measure(over_target), budget);
    }
  }
}

#endif

TEST_P(DcpIndexerShapeTest, MatchesCapacityBudget) {
  ModelArgs model_args;
  model_args.n_layers(4)
      .n_heads(2)
      .n_kv_heads(2)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(16);
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat16;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 16;
  options.world_size = 1;
  options.n_local_kv_heads = 2;
  options.kv_split_size = effective_kv_split_size();

  const auto element_count = [](const std::vector<int64_t>& dims) {
    return std::accumulate(
        dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
  };
  for (const bool quantized : {false, true}) {
    SCOPED_TRACE(quantized);
    options.indexer_cache_dtype = quantized ? "int8" : "auto";
    const KVCacheCapacity capacity =
        estimate_kv_cache_capacity(model_args, options);
    ParallelConfig::get_instance().kv_split_size(8).cp_size(8);
    const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
    ASSERT_TRUE(shape.has_index_cache_shape());
    EXPECT_EQ(shape.key_cache_shape()[0], capacity.n_blocks());
    EXPECT_EQ(shape.value_cache_shape()[0], capacity.n_blocks());
    EXPECT_EQ(shape.index_cache_shape()[0],
              capacity.n_blocks() * expected_factor());
    EXPECT_EQ(shape.has_index_cache_scale_shape(), quantized);
    int64_t index_bytes =
        element_count(shape.index_cache_shape()) * (quantized ? 1 : 2);
    if (quantized) {
      ASSERT_TRUE(shape.has_index_cache_scale_shape());
      EXPECT_EQ(shape.index_cache_scale_shape()[0],
                shape.index_cache_shape()[0]);
      const auto scale = torch::empty(
          shape.index_cache_scale_shape(),
          KVCacheCreateOptions(*capacity.model_layout()).index_scale_dtype());
      index_bytes += scale.nbytes();
    }
    EXPECT_EQ(index_bytes, capacity.n_blocks() * capacity.index_block_bytes());
  }

  model_args.index_n_heads(0);
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  EXPECT_FALSE(shape.has_index_cache_shape());
  EXPECT_FALSE(shape.has_index_cache_scale_shape());
}

TEST_P(DcpIndexerShapeTest, DraftUsesItsOwnSplitWithTargetBlockCount) {
  ModelArgs model_args;
  model_args.n_layers(1)
      .n_heads(2)
      .n_kv_heads(2)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(16);
  KVCacheCapacity target_capacity;
  target_capacity.n_blocks(3).block_size(16).kv_split_size(8);
  const KVCacheShape target_shape(
      target_capacity, model_args, /*world_size=*/1);
  KVCacheCapacity draft_capacity;
  draft_capacity.kv_split_size(effective_kv_split_size())
      .enable_indexer_cache_quant(true);

  const KVCacheShape draft_shape =
      build_speculative_draft_kv_cache_shape(target_shape,
                                             draft_capacity,
                                             model_args,
                                             /*block_size=*/16,
                                             /*draft_world_size=*/1,
                                             /*kv_cache_dtype=*/"auto",
                                             /*use_npu_nz_layout=*/false);

  EXPECT_EQ(draft_shape.key_cache_shape(), target_shape.key_cache_shape());
  ASSERT_TRUE(draft_shape.has_index_cache_shape());
  EXPECT_EQ(draft_shape.index_cache_shape().front(), 3 * expected_factor());
  ASSERT_TRUE(draft_shape.has_index_cache_scale_shape());
  EXPECT_EQ(draft_shape.index_cache_scale_shape().front(),
            draft_shape.index_cache_shape().front());
}

INSTANTIATE_TEST_SUITE_P(KvSplits,
                         DcpIndexerShapeTest,
                         ::testing::Values(1, 2, 4, 0));

}  // namespace xllm
