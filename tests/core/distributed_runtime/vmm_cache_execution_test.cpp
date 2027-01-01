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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/common/prefill_policy.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/batch/batch.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/manager/kv_cache_manager_factory.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"
#include "core/kv_cache/storage/linear_state_restore.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"
#include "core/kv_cache/storage/vmm_kv_tensor_allocator.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/dsa_metadata_builder.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_memory_resources.h"
#include "platform/device.h"
#include "platform/vmm_api.h"
#include "tests/core/distributed_runtime/distributed_vmm_coordinator_test_peer.h"
#include "tests/core/kv_cache/deepseek_v41_flash_args.h"

namespace xllm {
namespace {

constexpr size_t kBlockSize = 128;
constexpr char kTarget[] = "target";
constexpr char kDraft[] = "draft";

enum class Placement : int8_t { STATIC, FIXED, ELASTIC };

using Tensors = std::vector<torch::Tensor>;

void fill_rows(const Tensors& tensors, int32_t row, int32_t value) {
  for (const auto& tensor : tensors) {
    tensor[row].fill_(value++);
  }
}

void compare_rows(const Tensors& tensors, int32_t row, Tensors& reference) {
  // Capture the static execution by logical position. Physical block and
  // checkpoint IDs can differ between the three runs.
  if (reference.empty()) {
    reference.reserve(tensors.size());
    for (const auto& tensor : tensors) {
      reference.emplace_back(tensor[row].cpu());
    }
    return;
  }
  ASSERT_EQ(tensors.size(), reference.size());
  for (size_t i = 0; i < tensors.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(tensors[i].scalar_type(), reference[i].scalar_type());
    EXPECT_TRUE(torch::equal(tensors[i][row].cpu(), reference[i]));
  }
}

class VmmCacheExecutionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    Device device(/*device_index=*/0);
    device.set_device();
    device.init_device_context();
    page_size_ = vmm::get_recommended_granularity(device_.index());
    config_.enable_shared_kv_cache(false).phy_page_granularity_size(page_size_);
    LoadConfig::get_instance().enable_vmm_weights(false);
    estimate_.block_size = kBlockSize;
    estimate_.cache_size_in_bytes = 256 * 1024 * 1024;
    estimate_.max_seqs_per_batch = 2;
    estimate_.max_tokens_per_batch = 2 * kBlockSize;
    estimate_.max_tokens_per_chunk_for_prefill = kBlockSize;
    estimate_.max_linear_state_cache_slots = 8;
    estimate_.enable_prefix_cache = true;
    sampling_param_.is_embeddings = false;
  }

  void TearDown() override {
    config_ = saved_config_;
    LoadConfig::get_instance().enable_vmm_weights(saved_weights_);
  }

  Sequence make_sequence(const std::vector<int32_t>& prompt) {
    SequenceParams params;
    params.seq_capacity = prompt.size() + 8;
    params.enable_schedule_overlap = false;
    params.sampling_param = &sampling_param_;
    params.stopping_checker = &stopping_checker_;
    IncrementalDecoder decoder("prompt",
                               prompt.size(),
                               /*echo=*/false,
                               /*skip_special_tokens=*/true);
    return Sequence(/*index=*/0,
                    prompt,
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    params);
  }

  std::vector<KVCache> allocate_tensors(const KVCacheAllocation& allocation,
                                        const std::string& id,
                                        CacheNamespace cache_namespace) {
    KVCacheCreateOptions options(*allocation.layout);
    options.device(device_).model_id(id);
    if (config_.enable_vmm_kvcache()) {
      options.enable_vmm_kvcache(true).tensor_allocator(
          create_vmm_kv_tensor_allocator(
              resources_.kv_cache_memory(), id, cache_namespace, allocation));
    }
    std::vector<KVCache> caches;
    allocate_kv_caches(caches, allocation.shape, options);
    return caches;
  }

  void run_prefix_reuse(const ModelArgs& args,
                        KVCachePlan plan,
                        size_t padding_pages,
                        size_t total_pages,
                        Placement placement,
                        size_t weight_pages = 0) {
    SCOPED_TRACE(static_cast<int32_t>(placement));
    SCOPED_TRACE(weight_pages);
    LoadConfig::get_instance().enable_vmm_weights(weight_pages != 0);
    const bool use_vmm = placement != Placement::STATIC;
    const bool elastic = placement == Placement::ELASTIC;
    config_.enable_vmm_kvcache(use_vmm).vmm_elastic(elastic);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    auto& capacity = plan.capacity;
    const size_t tokens = capacity.n_blocks() / 2 * kBlockSize;
    auto [manager, shape] = create_manager(
        args, plan, *coordinator, padding_pages, total_pages, weight_pages);
    if (use_vmm && plan.draft_capacity) {
      EXPECT_EQ(plan.vmm_layout->physical_pages(page_size_), padding_pages);
      ASSERT_EQ(manager->num_blocks(), 2 * tokens / kBlockSize);
    }
    const auto allocation = plan.bind(std::move(shape));
    auto caches = allocate_tensors(allocation, kTarget, CacheNamespace::MAIN);
    std::vector<KVCache> draft;
    Tensors history;
    Tensors state;
    if (allocation.draft) {
      draft = allocate_tensors(
          *allocation.draft, kDraft, CacheNamespace::SPEC_DRAFT);
      if (use_vmm) {
        ASSERT_TRUE(resources_.kv_cache_memory().bind_mapping_group(
            kTarget, {kTarget, kDraft}));
      }
      ASSERT_EQ(caches.size(), 2u);
      ASSERT_EQ(draft.size(), 1u);
      EXPECT_EQ(allocation.layout->layer(1).topk_source, 0);
      EXPECT_FALSE(caches[1].get_index_cache().defined());
      history = {caches[0].get_k_cache(),
                 caches[0].get_v_cache(),
                 caches[0].get_index_cache(),
                 caches[1].get_k_cache(),
                 caches[1].get_v_cache(),
                 draft[0].get_k_cache(),
                 draft[0].get_v_cache(),
                 draft[0].get_index_cache()};
    } else {
      ASSERT_EQ(caches.size(), 4u);
      history = {caches.back().get_k_cache(), caches.back().get_v_cache()};
      if (args.index_n_heads() > 0) {
        history.emplace_back(caches.back().get_index_cache());
      }
      int64_t state_bytes = 0;
      state.reserve(6);
      for (size_t i = 0; i < 3; ++i) {
        state.emplace_back(caches[i].get_conv_cache());
        EXPECT_EQ(state.back().scalar_type(), torch::kBFloat16);
        state.emplace_back(caches[i].get_ssm_cache());
        EXPECT_EQ(state.back().scalar_type(), torch::kFloat32);
        state_bytes += caches[i].get_conv_cache().nbytes() +
                       caches[i].get_ssm_cache().nbytes();
      }
      EXPECT_EQ(state_bytes, capacity.linear_cache_size_in_bytes());
    }
    for (const auto& tensor : history) {
      ASSERT_TRUE(tensor.defined());
      EXPECT_EQ(tensor.scalar_type(), torch::kBFloat16);
    }
    manager->reserve_virtual_memory_padding_blocks();
    const size_t resident_pages = padding_pages + weight_pages;
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), resident_pages);
      EXPECT_EQ(pool_.num_committed(),
                elastic ? resident_pages : pool_.num_total());
    }
    const auto exercise = [&] {
      exercise_prefix_reuse(args,
                            *manager,
                            *coordinator,
                            caches,
                            history,
                            state,
                            tokens,
                            resident_pages);
    };
    ASSERT_NO_FATAL_FAILURE(exercise());
    if (weight_pages != 0) {
      auto& allocator = coordinator->vmm_kv_page_allocator();
      const auto suspend = allocator.begin_suspend(kTarget);
      ASSERT_TRUE(suspend);
      coordinator->release_weight_pages(kTarget);
      allocator.unmap_pages(kTarget, *suspend);
      coordinator->release_kv_mapping_budget(kTarget, *suspend);
      allocator.finish_suspend(kTarget);
      pool_.trim_idle();
      EXPECT_EQ(pool_.num_available(), pool_.num_active());
      EXPECT_EQ(coordinator->get_free_pages_for_model(kTarget),
                pool_.num_total());

      const auto resume = allocator.begin_resume(kTarget);
      ASSERT_TRUE(resume);
      const bool resumed =
          coordinator->try_reserve_model_memory(kTarget, *resume) &&
          allocator.map_pages(kTarget, *resume) &&
          coordinator->restore_weight_pages(kTarget);
      allocator.finish_resume(kTarget, resumed);
      ASSERT_TRUE(resumed);
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), resident_pages);
      ASSERT_NO_FATAL_FAILURE(exercise());
      coordinator->release_weight_pages(kTarget);
    }
    manager.reset();
    if (use_vmm) {
      // The manager has released its padding block, so every page can return.
      ASSERT_TRUE(
          coordinator->vmm_kv_page_allocator().unregister_model(kTarget));
      pool_.trim_idle();
      EXPECT_EQ(pool_.num_available(), pool_.num_active());
      EXPECT_EQ(pool_.num_committed(), elastic ? 0u : pool_.num_total());
      EXPECT_EQ(coordinator->get_worker_free_page_counts(),
                (std::vector<size_t>{pool_.num_total()}));
    }
  }

  void exercise_prefix_reuse(const ModelArgs& args,
                             KVCacheManager& manager,
                             DistributedVmmCoordinator& coordinator,
                             std::vector<KVCache>& caches,
                             const Tensors& history,
                             const Tensors& state,
                             size_t tokens,
                             size_t resident_pages) {
    auto& allocator = coordinator.vmm_kv_page_allocator();
    const bool use_vmm = config_.enable_vmm_kvcache();
    const bool elastic = config_.vmm_elastic();
    // Each 1.5 MiB SSM slot crosses a page boundary after padding.
    // All Conv rows still share their first page.
    const size_t prefix_pages = resident_pages + state.size() / 2;
    const auto prepare_input = [&](Sequence& seq, uint32_t token_budget) {
      Batch batch;
      batch.add(&seq, token_budget);
      return batch.prepare_forward_input(args);
    };
    // Block zero is padding, so the last token needs a new history page.
    const std::vector<int32_t> prompt(tokens + 1, 17);
    Sequence source = make_sequence(prompt);
    manager.allocate_shared(&source);
    ASSERT_EQ(source.kv_cache_tokens_num(), 0u);
    ASSERT_FALSE(source.kv_state().has_any_blocks());
    ASSERT_TRUE(manager.allocate(&source, kBlockSize));
    ASSERT_EQ(source.kv_state().num_blocks(BlockType::KV), 1u);
    const int32_t prefix = source.kv_state().blocks(BlockType::KV).front().id();
    fill_rows(history, prefix, 1);
    const int32_t checkpoint = source.get_linear_state_slot_id();
    ASSERT_EQ(checkpoint >= 0, !state.empty());
    if (use_vmm) {
      ASSERT_EQ(pool_.num_active() - pool_.num_available(), prefix_pages);
    }
    fill_rows(state, checkpoint, 11);
    compare_rows(history, prefix, prefix_reference_);
    compare_rows(state, checkpoint, state_reference_);
    {
      const auto input = prepare_input(source, kBlockSize);
      const auto& slots = input.input_params.attention.device.new_cache_slots;
      ASSERT_EQ(slots.numel(), kBlockSize);
      EXPECT_EQ(slots[0].item<int32_t>(), prefix * kBlockSize);
    }
    // Advancing past the chunk publishes the recurrent checkpoint.
    ASSERT_TRUE(manager.allocate(&source, kBlockSize + 1));
    manager.deallocate(&source);

    for (int32_t replay = 0; replay < 2; ++replay) {
      SCOPED_TRACE(replay);
      Sequence seq = make_sequence(prompt);
      manager.allocate_shared(&seq);
      ASSERT_EQ(seq.kv_cache_tokens_num(), kBlockSize);
      ASSERT_EQ(seq.kv_state().num_blocks(BlockType::KV), 1u);
      ASSERT_EQ(seq.kv_state().blocks(BlockType::KV).front().id(), prefix);
      ASSERT_EQ(seq.get_linear_state_slot_id(), checkpoint);
      if (use_vmm && replay == 0) {
        if (!state.empty()) {
          ASSERT_TRUE(coordinator.try_reserve_pages(kTarget,
                                                    /*dp_rank=*/0,
                                                    /*physical_pages=*/1));
          EXPECT_EQ(
              manager.check_cache_capacity(
                  {{&seq, tokens}}, CacheCapacityCheck::AVAILABLE_CAPACITY),
              CacheCapacityStatus::WAIT_FOR_CAPACITY);
          coordinator.release_pages(
              kTarget, /*dp_rank=*/0, /*physical_pages=*/1);
          DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
              coordinator);
          EXPECT_EQ(
              manager.check_cache_capacity(
                  {{&seq, tokens}}, CacheCapacityCheck::AVAILABLE_CAPACITY),
              CacheCapacityStatus::CAN_ATTEMPT);
        }
        // History and the mandatory private output must roll back together
        // when the worker lacks one page.
        const auto held = pool_.allocate_pages_from_right(1);
        ASSERT_EQ(held.size(), 1u);
        EXPECT_FALSE(manager.allocate(&seq, tokens));
        pool_.release_reserved_pages(held);
        EXPECT_EQ(pool_.num_active() - pool_.num_available(), prefix_pages);
        EXPECT_EQ(seq.kv_cache_tokens_num(), kBlockSize);
        ASSERT_EQ(seq.kv_state().num_blocks(BlockType::KV), 1u);
        EXPECT_EQ(seq.kv_state().blocks(BlockType::KV).front().id(), prefix);
        EXPECT_EQ(seq.get_linear_state_slot_id(), checkpoint);
        EXPECT_EQ(coordinator.get_worker_free_page_counts(),
                  (std::vector<size_t>{pool_.num_total() - prefix_pages}));
        DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
            coordinator);
      }
      ASSERT_TRUE(manager.allocate(&seq, tokens));
      if (use_vmm) {
        EXPECT_EQ(pool_.num_committed(), pool_.num_total());
        EXPECT_EQ(pool_.num_available(), 0u);
      }
      const auto blocks = seq.kv_state().blocks(BlockType::KV);
      ASSERT_EQ(blocks.size(), tokens / kBlockSize);
      ASSERT_EQ(blocks.front().id(), prefix);
      const int32_t last = blocks.back().id();
      auto input = prepare_input(seq, tokens - kBlockSize);
      const auto& slots = input.input_params.attention.device.new_cache_slots;
      ASSERT_EQ(slots.numel(), tokens - kBlockSize);
      ASSERT_EQ(slots[-1].item<int32_t>(), (last + 1) * kBlockSize - 1);
      fill_rows(history, last, 21);
      compare_rows(history, last, growth_reference_);
      compare_rows(history, prefix, prefix_reference_);
      if (!state.empty()) {
        ASSERT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 2u);
        const auto& embedding = input.input_params.embedding;
        ASSERT_EQ(embedding.linear_state_read_ids,
                  (std::vector<int32_t>{checkpoint}));
        ASSERT_EQ(embedding.linear_state_ids.size(), 1u);
        const int32_t live = embedding.linear_state_ids.front();
        ASSERT_EQ(live, seq.get_linear_state_slot_id());
        ASSERT_GT(live, 0);
        ASSERT_NE(live, checkpoint);
        std::vector<int64_t> validity{0};
        restore_linear_state_slots(caches,
                                   embedding.linear_state_ids,
                                   embedding.linear_state_read_ids,
                                   validity,
                                   /*reads_distinct_state=*/false);
        EXPECT_EQ(validity.front(), 1);
        compare_rows(state, live, state_reference_);
        fill_rows(state, live, 31);
        compare_rows(state, live, private_state_reference_);
        compare_rows(state, checkpoint, state_reference_);
      }
      manager.deallocate_without_cache(&seq);
      EXPECT_FALSE(seq.kv_state().has_any_blocks());
      if (use_vmm) {
        // Cancellation drops the sequence, but the exported forward input
        // still owns the private state and history until execution ends.
        allocator.trim_kv_cache(kTarget, /*dp_rank=*/0);
        ASSERT_EQ(pool_.num_available(), 0u);
        compare_rows(history, last, growth_reference_);
        if (!state.empty()) {
          compare_rows(state,
                       input.input_params.embedding.linear_state_ids.front(),
                       private_state_reference_);
        }
        input.runtime.cache_lease.reset();
        allocator.trim_kv_cache(kTarget, /*dp_rank=*/0);
        pool_.trim_idle();
        EXPECT_EQ(pool_.num_active() - pool_.num_available(), prefix_pages);
        EXPECT_EQ(pool_.num_committed(),
                  elastic ? prefix_pages : pool_.num_total());
        DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
            coordinator);
      }
    }
    ASSERT_TRUE(manager.evict_device_prefix_cache());
  }

  KVCacheManagerFactoryResult create_manager(
      const ModelArgs& args,
      KVCachePlan& plan,
      DistributedVmmCoordinator& coordinator,
      size_t padding_pages,
      size_t total_pages,
      size_t weight_pages = 0) {
    const bool use_vmm = config_.enable_vmm_kvcache();
    const bool elastic = config_.vmm_elastic();
    if (use_vmm) {
      runtime::Options runtime_options;
      runtime_options.devices({device_})
          .model_impl("python")
          .model_id(kTarget)
          .enable_prefix_cache(estimate_.enable_prefix_cache);
      if (plan.draft_capacity) {
        runtime_options.speculative_algorithm("mtp");
      }
      plan.vmm_layout = KVCapacityPlanner::prepare_virtual_memory(
          runtime_options,
          plan.capacity,
          plan.draft_capacity ? &*plan.draft_capacity : nullptr,
          [&](int64_t resident_bytes) {
            EXPECT_EQ(resident_bytes, 0);
            resources_.init(device_);
            const size_t pool_pages = total_pages + weight_pages;
            resources_.init_physical_page_pool(
                pool_pages,
                elastic ? padding_pages : pool_pages,
                elastic,
                /*growth_memory_reserve_bytes=*/0);
            coordinator.init_page_budget(pool_pages,
                                         /*dp_size=*/1,
                                         /*worker_count=*/1,
                                         page_size_,
                                         /*enable_prealloc=*/false);
            if (weight_pages != 0) {
              EXPECT_TRUE(
                  coordinator.reserve_weight_pages(kTarget, weight_pages));
            }
            return coordinator.kv_cache_page_capacity(kTarget);
          });
      EXPECT_TRUE(plan.vmm_layout);
    }

    KVCacheManager::Options options;
    options.model_id(kTarget)
        .block_size(kBlockSize)
        .num_blocks(static_cast<uint32_t>(plan.capacity.n_blocks()))
        .enable_prefix_cache(estimate_.enable_prefix_cache)
        .enable_linear_state(
            plan.capacity.model_layout()->enable_linear_attention())
        .enable_vmm_kvcache(use_vmm)
        .max_seqs_per_batch(estimate_.max_seqs_per_batch)
        .max_tokens_per_batch(estimate_.max_tokens_per_batch);
    const PrefillPolicy prefill(estimate_.max_tokens_per_batch,
                                estimate_.max_tokens_per_chunk_for_prefill,
                                /*enable_chunked_prefill=*/true,
                                /*enable_fair_budget=*/false);
    auto& allocator = coordinator.vmm_kv_page_allocator();
    return KVCacheManagerFactory::create(
        plan.capacity,
        args,
        estimate_.world_size,
        estimate_.dtype,
        std::move(options),
        prefill,
        /*transfer_coordinator=*/nullptr,
        /*dp_size=*/1,
        /*host_validation_options=*/std::nullopt,
        use_vmm ? &plan.vmm_layout.value() : nullptr,
        use_vmm ? &allocator : nullptr);
  }

  void run_packed_mla(const ModelArgs& args, Placement placement) {
    SCOPED_TRACE(static_cast<int32_t>(placement));
    const bool use_vmm = placement != Placement::STATIC;
    const bool elastic = placement == Placement::ELASTIC;
    config_.enable_vmm_kvcache(use_vmm).vmm_elastic(elastic);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    KVCachePlan plan;
    plan.capacity = KVCacheEstimator(args).estimate(estimate_);
    // Two packed K/V owners share one index and one index scale.
    constexpr size_t kPaddingPages = 4;
    constexpr size_t kTotalPages = kPaddingPages + 2;
    auto [manager, shape] =
        create_manager(args, plan, *coordinator, kPaddingPages, kTotalPages);
    auto caches = allocate_tensors(
        plan.bind(std::move(shape)), kTarget, CacheNamespace::MAIN);
    manager->reserve_virtual_memory_padding_blocks();
    ASSERT_EQ(caches.size(), 2u);
    for (const auto& cache : caches) {
      const auto key = cache.get_k_cache();
      const auto value = cache.get_v_cache();
      EXPECT_EQ(key.scalar_type(), torch::kChar);
      EXPECT_EQ(key.size(-1), 656);
      EXPECT_EQ(key.stride(0), kBlockSize * 656);
      EXPECT_EQ(key.stride(1), 656);
      ASSERT_EQ(key.data_ptr(), value.data_ptr());
      EXPECT_EQ(key.strides(), value.strides());
    }
    const auto index = caches[0].get_index_cache();
    const auto scale = caches[0].get_indexer_cache_scale();
    ASSERT_TRUE(scale.has_value());
    EXPECT_EQ(index.scalar_type(), torch::kChar);
    EXPECT_EQ(index.stride(0), kBlockSize * 128);
    EXPECT_EQ(scale->scalar_type(), torch::kFloat16);
    EXPECT_EQ(scale->stride(0), kBlockSize);
    EXPECT_FALSE(caches[1].get_index_cache().defined());
    EXPECT_FALSE(caches[1].get_indexer_cache_scale().has_value());

    // Block 0 is padding. Block 24 crosses the 2 MiB boundary inside a
    // 656-byte token row, so each layer needs exactly one additional page.
    const std::vector<int32_t> prompt(24 * kBlockSize, 17);
    Sequence seq = make_sequence(prompt);
    ASSERT_TRUE(manager->allocate(&seq, 23 * kBlockSize));
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), kPaddingPages);
      EXPECT_EQ(coordinator->get_free_pages_for_model(kTarget), 2u);
    }
    ASSERT_TRUE(manager->allocate(&seq, prompt.size()));
    const int32_t last = seq.kv_state().blocks(BlockType::KV).back().id();
    ASSERT_EQ(last, 24);
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), kTotalPages);
      EXPECT_EQ(coordinator->get_free_pages_for_model(kTarget), 0u);
    }
    const auto key = caches[0].get_k_cache()[last];
    const auto bytes = torch::arange(key.numel(), torch::kInt32)
                           .remainder(127)
                           .to(torch::kChar)
                           .reshape_as(key);
    caches[0].get_v_cache()[last].copy_(bytes);
    const Tensors rows{caches[1].get_k_cache(), index, *scale};
    fill_rows(rows, last, 11);
    EXPECT_TRUE(torch::equal(key.cpu(), bytes));
    compare_rows(rows, last, growth_reference_);
    manager->deallocate_without_cache(&seq);
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), kPaddingPages);
      manager.reset();
      ASSERT_TRUE(
          coordinator->vmm_kv_page_allocator().unregister_model(kTarget));
      pool_.trim_idle();
      EXPECT_EQ(pool_.num_available(), pool_.num_active());
      EXPECT_EQ(pool_.num_committed(), elastic ? 0u : kTotalPages);
    }
  }

  void run_without_checkpoint_pages(const ModelArgs& args) {
    config_.enable_vmm_kvcache(true).vmm_elastic(true);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    KVCachePlan plan;
    plan.capacity = KVCacheEstimator(args).estimate(estimate_);
    // KV, Conv and SSM padding take eight pages. The first live SSM slot
    // needs another three. A second slot cannot fit even with free IDs.
    auto [manager, shape] = create_manager(args,
                                           plan,
                                           *coordinator,
                                           /*padding_pages=*/8,
                                           /*total_pages=*/11);
    auto caches = allocate_tensors(
        plan.bind(std::move(shape)), kTarget, CacheNamespace::MAIN);
    manager->reserve_virtual_memory_padding_blocks();
    const std::vector<int32_t> prompt(kBlockSize + 1, 17);
    Sequence seq = make_sequence(prompt);
    ASSERT_TRUE(manager->allocate(&seq, kBlockSize));
    const int32_t live = seq.get_linear_state_slot_id();
    ASSERT_GT(live, 0);
    const Tensors state{caches.front().get_conv_cache(),
                        caches.front().get_ssm_cache()};
    fill_rows(state, live, 11);
    compare_rows(state, live, state_reference_);
    const auto forward = [&](uint32_t count) {
      Batch batch;
      batch.add(&seq, count);
      return batch.prepare_forward_input(args);
    };
    forward(kBlockSize);
    ASSERT_EQ(pool_.num_available(), 0u);
    EXPECT_EQ(
        manager->check_cache_capacity({{&seq, seq.num_tokens()}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
        CacheCapacityStatus::CAN_ATTEMPT);
    ASSERT_TRUE(manager->allocate(&seq));
    ASSERT_EQ(seq.get_linear_state_slot_id(), live);
    EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::LINEAR), 0u);
    forward(/*count=*/1);
    seq.append_token(Token(/*id=*/23));
    ASSERT_TRUE(manager->allocate(&seq));
    {
      const auto input = forward(/*count=*/1);
      const auto& embedding = input.input_params.embedding;
      EXPECT_EQ(embedding.linear_state_read_ids, (std::vector<int32_t>{live}));
      EXPECT_EQ(embedding.linear_state_ids, (std::vector<int32_t>{live}));
      compare_rows(state, live, state_reference_);
    }
    manager->deallocate_without_cache(&seq);
    Sequence miss = make_sequence(prompt);
    manager->allocate_shared(&miss);
    EXPECT_EQ(miss.kv_cache_tokens_num(), 0u);
    EXPECT_EQ(pool_.num_active() - pool_.num_available(), 8u);
    EXPECT_TRUE(manager->evict_device_prefix_cache());
    manager.reset();
    ASSERT_TRUE(coordinator->vmm_kv_page_allocator().unregister_model(kTarget));
    pool_.trim_idle();
    EXPECT_EQ(pool_.num_committed(), 0u);
  }

  void run_compressed(const ModelArgs& args, Placement placement) {
    SCOPED_TRACE(static_cast<int32_t>(placement));
    const bool use_vmm = placement != Placement::STATIC;
    const bool elastic = placement == Placement::ELASTIC;
    config_.enable_vmm_kvcache(use_vmm).vmm_elastic(elastic);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    KVCachePlan plan;
    plan.capacity = KVCacheEstimator(args).estimate(estimate_);
    // Each C4 layer has three history tensors and five window tensors.
    // C128 has one history and three window tensors. Six SWA rows need a
    // second KV and SCORE page per C4 layer, in addition to the 96 C4 keys.
    constexpr size_t kPaddingPages = 30 * (3 + 5) + 31 * (1 + 3);
    constexpr size_t kTotalPages = kPaddingPages + 30 * (2 + 5);
    auto [manager, shape] =
        create_manager(args, plan, *coordinator, kPaddingPages, kTotalPages);
    auto& allocator = coordinator->vmm_kv_page_allocator();
    const auto allocation = plan.bind(std::move(shape));
    auto caches = allocate_tensors(allocation, kTarget, CacheNamespace::MAIN);
    manager->reserve_virtual_memory_padding_blocks();
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), kPaddingPages);
    }

    constexpr size_t kCheckpoint = 128 * kBlockSize;
    std::vector<std::vector<DSACacheInfo>> cache_info;
    std::vector<DSAGroupInfo> groups;
    layer::DSAMetadataBuilder::build_cache_info(
        args.compress_ratios(),
        allocation.layout->cache_tables(),
        kBlockSize,
        cache_info,
        groups);
    ASSERT_EQ(caches.size(), 61u);
    ASSERT_TRUE(caches[2].get_indexer_cache_scale());
    const auto select_slots = [&](const Sequence& sequence,
                                  const ForwardInput& input,
                                  Tensors& rows) {
      const auto metadata = layer::DSAMetadataBuilder::build(
          input.input_params, input.positions, cache_info, groups);
      const auto& slots = metadata.dsa_metadata->slot_mappings;
      ASSERT_EQ(slots.size(), caches.size());
      // The first two layers use C128. The third uses C4 for KEY,
      // quantized INDEX and its scale, all at the same compressed position.
      ASSERT_EQ(slots[2][0].numel(), 32);
      ASSERT_EQ(slots[0][0].numel(), 1);
      EXPECT_TRUE(torch::equal(slots[2][0], slots[2][1]));
      EXPECT_TRUE(torch::equal(slots[2][0], slots[2][7]));
      const auto& window = slots[2][2];
      ASSERT_EQ(window.numel(), kBlockSize);
      for (size_t i = 3; i <= 6; ++i) {
        EXPECT_TRUE(torch::equal(window, slots[2][i]));
      }
      for (size_t i = 1; i <= 3; ++i) {
        EXPECT_TRUE(torch::equal(window, slots[0][i]));
      }
      const int32_t swa =
          sequence.kv_state().blocks(BlockType::SWA).back().id();
      ASSERT_EQ(window[-1].item<int32_t>(), (swa + 1) * kBlockSize - 1);
      const int32_t c4 = sequence.kv_state().blocks(BlockType::C4).back().id();
      const int32_t c128 =
          sequence.kv_state().blocks(BlockType::C128).back().id();
      const bool prefix = sequence.kv_cache_tokens_num() == kCheckpoint;
      const int32_t c4_slot = slots[2][0][-1].item<int32_t>();
      const int32_t c128_slot = slots[0][0].item<int32_t>();
      ASSERT_EQ(c4_slot, c4 * kBlockSize + (prefix ? 127 : 31));
      ASSERT_EQ(c128_slot, c128 * kBlockSize + (prefix ? 127 : 0));
      rows = {caches[2].get_k_cache().flatten(0, 1)[c4_slot],
              caches[2].get_index_cache().flatten(0, 1)[c4_slot],
              caches[2].get_indexer_cache_scale()->flatten(0, 1)[c4_slot],
              caches[0].get_k_cache().flatten(0, 1)[c128_slot],
              caches[2].get_swa_cache()[swa][-1],
              caches[2].get_compress_kv_state()[swa][-1],
              caches[2].get_compress_score_state()[swa][-1],
              caches[2].get_compress_index_kv_state()[swa][-1],
              caches[2].get_compress_index_score_state()[swa][-1],
              caches[0].get_swa_cache()[swa][-1],
              caches[0].get_compress_kv_state()[swa][-1],
              caches[0].get_compress_score_state()[swa][-1]};
    };

    Tensors prefix;
    const std::vector<int32_t> prompt(kCheckpoint + kBlockSize, 17);
    Sequence source = make_sequence(prompt);
    for (size_t start = 0; start < kCheckpoint; start += kBlockSize) {
      if (use_vmm && start == 14 * 4 * kBlockSize) {
        // The next logical block still fits on padding's page. Growing
        // one more block would charge 30 KEY pages, one per C4 layer.
        constexpr size_t kHeldPages = kTotalPages - kPaddingPages - 29;
        ASSERT_TRUE(coordinator->try_reserve_pages(kTarget, 0, kHeldPages));
        const auto status = [&](size_t tokens) {
          return manager->check_cache_capacity(
              {{&source, tokens}}, CacheCapacityCheck::AVAILABLE_CAPACITY);
        };
        EXPECT_EQ(status(start + 1), CacheCapacityStatus::CAN_ATTEMPT);
        EXPECT_EQ(status(start + 4 * kBlockSize + 1),
                  CacheCapacityStatus::WAIT_FOR_CAPACITY);
        coordinator->release_pages(kTarget, 0, kHeldPages);
        DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
            *coordinator);
      }
      // IDs 1..15 share padding's KEY page. Leave the worker one page
      // short when C4 first crosses that boundary, then retry the chunk.
      if (use_vmm && start == 15 * 4 * kBlockSize) {
        constexpr size_t kHeldPages = kTotalPages - kPaddingPages - 29;
        const auto held = pool_.allocate_pages_from_right(kHeldPages);
        ASSERT_EQ(held.size(), kHeldPages);
        EXPECT_FALSE(manager->allocate(&source, start + kBlockSize));
        pool_.release_reserved_pages(held);
        EXPECT_EQ(source.kv_cache_tokens_num(), start);
        EXPECT_EQ(source.kv_state().num_blocks(BlockType::SWA), 60u);
        EXPECT_EQ(source.kv_state().num_blocks(BlockType::C4), 15u);
        EXPECT_EQ(source.kv_state().num_blocks(BlockType::C128), 1u);
        EXPECT_EQ(pool_.num_active() - pool_.num_available(), kPaddingPages);
        EXPECT_EQ(coordinator->get_worker_free_page_counts(),
                  (std::vector<size_t>{kTotalPages - kPaddingPages}));
        DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
            *coordinator);
      }
      ASSERT_TRUE(manager->allocate(&source, start + kBlockSize));
      Batch batch;
      batch.add(&source, kBlockSize);
      const auto input = batch.prepare_forward_input(args);
      if (start + kBlockSize == kCheckpoint) {
        ASSERT_NO_FATAL_FAILURE(select_slots(source, input, prefix));
        fill_rows(prefix, /*row=*/0, /*value=*/11);
        compare_rows(prefix, /*row=*/0, prefix_reference_);
      }
    }
    const int32_t c4 = source.kv_state().blocks(BlockType::C4).back().id();
    const int32_t c128 = source.kv_state().blocks(BlockType::C128).back().id();
    const int32_t swa = source.kv_state().blocks(BlockType::SWA).back().id();
    manager->deallocate(&source);

    for (int replay_index = 0; replay_index < 2; ++replay_index) {
      SCOPED_TRACE(replay_index);
      Sequence replay = make_sequence(prompt);
      manager->allocate_shared(&replay);
      ASSERT_EQ(replay.kv_cache_tokens_num(), kCheckpoint);
      ASSERT_EQ(replay.kv_state().blocks(BlockType::C4).back().id(), c4);
      ASSERT_EQ(replay.kv_state().blocks(BlockType::C128).back().id(), c128);
      ASSERT_EQ(replay.kv_state().blocks(BlockType::SWA).back().id(), swa);
      ASSERT_TRUE(manager->allocate(&replay));
      Batch batch(&replay);
      const auto input = batch.prepare_forward_input(args);
      Tensors growth;
      ASSERT_NO_FATAL_FAILURE(select_slots(replay, input, growth));
      fill_rows(growth, /*row=*/0, /*value=*/21);
      compare_rows(growth, /*row=*/0, growth_reference_);
      compare_rows(prefix, /*row=*/0, prefix_reference_);
      manager->deallocate_without_cache(&replay);
      EXPECT_FALSE(replay.kv_state().has_any_blocks());
      if (use_vmm) {
        // C128 still shares padding's page. Check its handles as well as
        // physical residency while only the forward owns the new blocks.
        const auto live = manager->capacity_snapshot(/*dp_rank=*/0);
        ASSERT_TRUE(live);
        for (const auto& partition : live->partitions) {
          EXPECT_GT(partition.blocks.used_blocks, 0u);
        }
        if (!elastic && replay_index == 1) {
          EXPECT_FALSE(manager->evict_device_prefix_cache());
        }
        EXPECT_EQ(pool_.num_active() - pool_.num_available(),
                  kPaddingPages + 2 * 30);
      }
    }
    if (elastic) {
      // The unrelated prompt fills the remainder of the mapped KEY page.
      // ID 48 needs new backing, but IDs 1..32 are now cache-only.
      constexpr size_t kHeldPages = kTotalPages - kPaddingPages - 2 * 30;
      ASSERT_TRUE(coordinator->try_reserve_pages(kTarget, 0, kHeldPages));
      const std::vector<int32_t> other_prompt(16 * 4 * kBlockSize, 23);
      Sequence other = make_sequence(other_prompt);
      for (size_t start = 0; start <= 15 * 4 * kBlockSize;
           start += kBlockSize) {
        ASSERT_TRUE(manager->allocate(&other, start + kBlockSize));
        Batch batch;
        batch.add(&other, kBlockSize);
        batch.prepare_forward_input(args);
      }
      const auto blocks = other.kv_state().blocks(BlockType::C4);
      ASSERT_EQ(blocks.size(), 16u);
      EXPECT_LE(blocks.back().id(), 32);
      EXPECT_EQ(coordinator->available_pages(kTarget, 0), 0u);
      coordinator->release_pages(kTarget, 0, kHeldPages);
      manager->deallocate_without_cache(&other);
    }
    EXPECT_TRUE(manager->evict_device_prefix_cache());
    manager.reset();
    if (use_vmm) {
      ASSERT_TRUE(allocator.unregister_model(kTarget));
      pool_.trim_idle();
      EXPECT_EQ(pool_.num_committed(), elastic ? 0u : kTotalPages);
      EXPECT_EQ(pool_.num_available(), pool_.num_active());
      EXPECT_EQ(coordinator->get_worker_free_page_counts(),
                (std::vector<size_t>{kTotalPages}));
    }
  }

  void run_window_wrap(const ModelArgs& args, bool elastic) {
    SCOPED_TRACE(elastic);
    config_.enable_vmm_kvcache(true).vmm_elastic(elastic);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    KVCachePlan plan;
    plan.capacity = KVCacheEstimator(args).estimate(estimate_);
    // One C4 and one C128 layer. The pool fits two C128 blocks, 64 C4
    // blocks and six SWA rows, including padding in all three partitions.
    constexpr size_t kPadding = 8 + 4;
    constexpr size_t kTotal = kPadding + 3 + 2;
    auto [manager, shape] =
        create_manager(args, plan, *coordinator, kPadding, kTotal);
    const auto allocation = plan.bind(std::move(shape));
    auto caches = allocate_tensors(allocation, kTarget, CacheNamespace::MAIN);
    manager->reserve_virtual_memory_padding_blocks();
    const std::vector<int32_t> prompt(6 * kBlockSize, 17);
    Sequence seq = make_sequence(prompt);
    const auto forward = [&](size_t tokens) {
      Batch batch;
      batch.add(&seq, tokens);
      return batch.prepare_forward_input(args);
    };
    const Tensors window{caches[0].get_swa_cache(),
                         caches[0].get_compress_kv_state(),
                         caches[0].get_compress_score_state(),
                         caches[0].get_compress_index_kv_state(),
                         caches[0].get_compress_index_score_state()};
    ASSERT_TRUE(manager->allocate(&seq, 2 * kBlockSize));
    auto first = forward(2 * kBlockSize);
    ASSERT_TRUE(manager->allocate(&seq, 3 * kBlockSize));
    forward(kBlockSize);
    const auto& state = seq.kv_state();
    ASSERT_EQ(state.blocks(BlockType::SWA).back().id(), 3);
    fill_rows(window, 2, 11);
    compare_rows(window, 2, prefix_reference_);

    // The first forward still reads both expired rows. ID 4 needs a second
    // page for each FP32 C4 accumulator. Leave the worker one page short.
    constexpr size_t kHeld = kTotal - kPadding - 1;
    ASSERT_TRUE(coordinator->try_reserve_pages(kTarget, 0, kHeld));
    const auto admission = [&]() {
      return manager->check_cache_capacity(
          {{&seq, 4 * kBlockSize, 4 * kBlockSize}},
          CacheCapacityCheck::AVAILABLE_CAPACITY);
    };
    EXPECT_EQ(admission(), CacheCapacityStatus::WAIT_FOR_CAPACITY);
    coordinator->release_pages(kTarget, 0, kHeld);
    DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
        *coordinator);
    EXPECT_EQ(admission(), CacheCapacityStatus::CAN_ATTEMPT);
    const auto held = pool_.allocate_pages_from_right(kHeld);
    ASSERT_EQ(held.size(), kHeld);
    EXPECT_FALSE(manager->allocate(&seq, 4 * kBlockSize));
    pool_.release_reserved_pages(held);
    EXPECT_EQ(pool_.num_active() - pool_.num_available(), kPadding);
    EXPECT_EQ(seq.kv_cache_tokens_num(), 3 * kBlockSize);
    ASSERT_EQ(state.num_blocks(BlockType::SWA), 3u);
    EXPECT_EQ(state.blocks(BlockType::SWA).back().id(), 3);
    compare_rows(window, 2, prefix_reference_);
    DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
        *coordinator);
    // ID 16 is alone on the next C4 KEY page. Keep that prefix live
    // while growing only SWA, then let the same growth reclaim its page.
    auto* history = state.blocks(BlockType::C4).back().manager();
    auto cached = history->allocate(15);
    ASSERT_EQ(cached.size(), 15u);
    ASSERT_EQ(cached.back().id(), 16);
    std::vector<Block> tail;
    tail.reserve(1);
    tail.emplace_back(std::move(cached.back()));
    Block::release(std::move(cached));
    history->cache(std::vector<int32_t>(history->block_size(), 23), tail);
    ASSERT_EQ(history->num_blocks_in_prefix_cache(), 1u);
    ASSERT_TRUE(coordinator->try_reserve_pages(kTarget, 0, kHeld - 1));
    EXPECT_FALSE(manager->allocate(&seq, 4 * kBlockSize));
    EXPECT_EQ(history->num_blocks_in_prefix_cache(), 1u);
    compare_rows(window, 2, prefix_reference_);
    Block::release(std::move(tail));
    ASSERT_TRUE(manager->allocate(&seq, 4 * kBlockSize));
    EXPECT_EQ(history->num_blocks_in_prefix_cache(), 0u);
    coordinator->release_pages(kTarget, 0, kHeld - 1);
    auto fourth = forward(kBlockSize);
    ASSERT_EQ(state.blocks(BlockType::SWA).back().id(), 4);
    ASSERT_EQ(pool_.num_active() - pool_.num_available(), kPadding + 2);
    fill_rows(window, 4, 21);
    compare_rows(window, 4, growth_reference_);
    compare_rows(window, 2, prefix_reference_);

    // Rotate beyond ID 4 and drop the request. Its last reader must keep
    // both pages mapped even though the logical table now starts with gaps.
    first.runtime.cache_lease.reset();
    for (size_t block : {5, 6}) {
      ASSERT_TRUE(manager->allocate(&seq, block * kBlockSize));
      forward(kBlockSize);
    }
    EXPECT_FALSE(state.blocks(BlockType::SWA)[3].is_valid());
    manager->deallocate_without_cache(&seq);
    ASSERT_EQ(pool_.num_active() - pool_.num_available(), kPadding + 2);
    compare_rows(window, 4, growth_reference_);
    fourth.runtime.cache_lease.reset();
    EXPECT_EQ(pool_.num_active() - pool_.num_available(), kPadding);
    manager.reset();
    ASSERT_TRUE(coordinator->vmm_kv_page_allocator().unregister_model(kTarget));
    pool_.trim_idle();
    EXPECT_EQ(pool_.num_available(), pool_.num_active());
    EXPECT_EQ(pool_.num_committed(), elastic ? 0u : kTotal);
  }

  void restore_v41(const ModelArgs& args, Placement placement) {
    SCOPED_TRACE(static_cast<int32_t>(placement));
    const bool use_vmm = placement != Placement::STATIC;
    const bool elastic = placement == Placement::ELASTIC;
    config_.enable_vmm_kvcache(use_vmm).vmm_elastic(elastic);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    KVCachePlan plan;
    plan.capacity = KVCacheEstimator(args).estimate(estimate_);
    // Encoder and decoder cover 40 windows. Three C2 sources own state pairs.
    constexpr size_t kPadding = 40 + 3 * 2 + 4 * 3;
    auto [manager, shape] =
        create_manager(args, plan, *coordinator, kPadding, kPadding + 5);
    auto allocation = plan.bind(std::move(shape));
    auto caches = allocate_tensors(allocation, kTarget, CacheNamespace::MAIN);
    manager->reserve_virtual_memory_padding_blocks();

    // Checkpoint rows live on mapped pages beyond the padding page.
    constexpr size_t kCheckpoint = 18 * kBlockSize;
    std::vector<int32_t> prompt(kCheckpoint + kBlockSize + 1, 17);
    Sequence source = make_sequence(prompt);
    const auto checkpoint_rows = [&](const Sequence& seq) {
      const auto& state = seq.kv_state();
      const int32_t c1 = state.blocks(BlockType::C1)[17].id();
      const int32_t c2 = state.blocks(BlockType::C2)[8].id();
      const int32_t swa = state.blocks(BlockType::SWA)[17].id();
      return Tensors{caches[20].get_k_cache()[c1],
                     caches[20].get_index_cache()[c1],
                     (*caches[20].get_indexer_cache_scale())[c1],
                     caches[2].get_k_cache()[c2],
                     caches[8].get_k_cache()[c2],
                     caches[14].get_k_cache()[c2],
                     caches[14].get_index_cache()[c2],
                     (*caches[14].get_indexer_cache_scale())[c2],
                     caches[14].get_compress_kv_state()[swa],
                     caches[14].get_compress_score_state()[swa],
                     caches[0].get_swa_cache()[swa]};
    };
    for (size_t start = 0; start < kCheckpoint; start += kBlockSize) {
      ASSERT_TRUE(manager->allocate(&source, start + kBlockSize));
      Batch batch;
      batch.add(&source, kBlockSize);
      batch.prepare_forward_input(args);
    }
    const auto rows = checkpoint_rows(source);
    auto* window = source.kv_state().blocks(BlockType::SWA).back().manager();
    auto* c2 = source.kv_state().blocks(BlockType::C2).back().manager();
    fill_rows(rows, kBlockSize - 1, 11);
    compare_rows(rows, kBlockSize - 1, prefix_reference_);
    ASSERT_TRUE(manager->allocate(&source, prompt.size()));
    {
      Batch batch;
      batch.add(&source, kBlockSize + 1);
      batch.prepare_forward_input(args);
    }
    manager->deallocate(&source);

    for (const bool fork : {false, true}) {
      SCOPED_TRACE(fork);
      if (fork) {
        prompt[kCheckpoint] = 23;
      }
      Sequence resumed = make_sequence(prompt);
      manager->allocate_shared(&resumed);
      const auto& state = resumed.kv_state();
      ASSERT_EQ(state.kv_cache_tokens_num(), kCheckpoint);
      ASSERT_EQ(state.shared_blocks_num(BlockType::C1), 18u);
      ASSERT_EQ(state.shared_blocks_num(BlockType::C2), 9u);
      ASSERT_TRUE(state.blocks(BlockType::SWA).back().is_valid());
      EXPECT_FALSE(state.swa_replay_start());
      compare_rows(checkpoint_rows(resumed), kBlockSize - 1, prefix_reference_);
      ASSERT_TRUE(manager->allocate(&resumed, kCheckpoint + 1));
      {
        Batch batch;
        batch.add(&resumed, 1);
        const auto input = batch.prepare_forward_input(args);
        const auto& tables = input.input_params.multi_block_tables;
        ASSERT_EQ(tables.size(), 4u);
        EXPECT_EQ(input.positions[0].item<int32_t>(), kCheckpoint);
        const int32_t decoder = tables[3][0][-1].item<int32_t>();
        ASSERT_GT(decoder, 0);
        fill_rows({caches[25].get_swa_cache()[decoder]}, 0, 51);
        compare_rows(
            {caches[25].get_swa_cache()[decoder]}, 0, state_reference_);
        const int32_t next = tables[0][0][-1].item<int32_t>();
        ASSERT_NE(next, state.blocks(BlockType::SWA)[17].id());
        // The first half of a new pair must park in private state.
        fill_rows({caches[14].get_compress_kv_state()[next],
                   caches[14].get_compress_score_state()[next]},
                  0,
                  61);
        compare_rows(
            checkpoint_rows(resumed), kBlockSize - 1, prefix_reference_);
        manager->deallocate_without_cache(&resumed);
        EXPECT_FALSE(resumed.kv_state().has_any_blocks());
      }
    }
    if (use_vmm) {
      // A missing C2 group must move both histories to the preceding
      // checkpoint, even though the window and C1 still cover the fork.
      Sequence earlier = make_sequence(prompt);
      const auto hashes = earlier.block_hashes(2 * kBlockSize);
      ASSERT_TRUE(
          c2->evict_cached_block(hashes[kCheckpoint / (2 * kBlockSize) - 1]));
      manager->allocate_shared(&earlier);
      EXPECT_EQ(earlier.kv_cache_tokens_num(), kCheckpoint - 2 * kBlockSize);
      EXPECT_EQ(earlier.kv_state().shared_blocks_num(BlockType::C1), 16u);
      EXPECT_EQ(earlier.kv_state().shared_blocks_num(BlockType::C2), 8u);
      manager->deallocate_without_cache(&earlier);

      // The remaining C1/C2 pages cannot reconstruct missing SWA state.
      ASSERT_GT(
          window->evict_prefix_cache(window->num_blocks_in_prefix_cache()), 0u);
      Sequence miss = make_sequence(prompt);
      manager->allocate_shared(&miss);
      EXPECT_EQ(miss.kv_cache_tokens_num(), 0u);
      EXPECT_FALSE(miss.kv_state().has_any_blocks());
      EXPECT_FALSE(miss.kv_state().swa_replay_start());
    }
    EXPECT_TRUE(manager->evict_device_prefix_cache());
    manager.reset();
    if (use_vmm) {
      ASSERT_TRUE(
          coordinator->vmm_kv_page_allocator().unregister_model(kTarget));
      pool_.trim_idle();
      EXPECT_EQ(pool_.num_available(), pool_.num_active());
      EXPECT_EQ(pool_.num_committed(), elastic ? 0u : kPadding + 5);
      EXPECT_EQ(coordinator->get_worker_free_page_counts(),
                (std::vector<size_t>{kPadding + 5}));
    }
  }

  void run_v41(const ModelArgs& args, Placement placement) {
    SCOPED_TRACE(static_cast<int32_t>(placement));
    const bool use_vmm = placement != Placement::STATIC;
    const bool elastic = placement == Placement::ELASTIC;
    config_.enable_vmm_kvcache(use_vmm).vmm_elastic(elastic);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    KVCachePlan plan;
    plan.capacity = KVCacheEstimator(args).estimate(estimate_);
    // Each of the four sources maps KEY, INDEX and optionally SCALE. Five
    // extra KEY pages fit two more C1 pages and one per C2 source.
    const size_t padding =
        40 + 3 * 2 +
        (plan.capacity.model_layout()->enable_indexer_cache_quant() ? 12u : 8u);
    auto [manager, shape] =
        create_manager(args, plan, *coordinator, padding, padding + 5);
    const auto allocation = plan.bind(std::move(shape));
    auto caches = allocate_tensors(allocation, kTarget, CacheNamespace::MAIN);
    manager->reserve_virtual_memory_padding_blocks();
    ASSERT_EQ(caches.size(), 40u);
    const auto& reader = allocation.layout->layer(25);
    ASSERT_EQ(reader.kv_source, args.candidate_source_layer_id());
    ASSERT_EQ(reader.topk_source, 24);
    const auto& candidate = caches[*reader.kv_source];
    // With padding at ID zero, 30 full chunks occupy two C1 KEY pages and
    // one KEY page per C2 source. Split the next C2 pair across forwards.
    constexpr size_t kTokens = 30 * kBlockSize;
    const std::vector<int32_t> prompt(kTokens + 2, 17);
    Sequence seq = make_sequence(prompt);
    for (size_t start = 0; start < kTokens; start += kBlockSize) {
      ASSERT_TRUE(manager->allocate(&seq, start + kBlockSize));
      Batch batch;
      batch.add(&seq, kBlockSize);
      batch.prepare_forward_input(args);
    }
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), padding + 1);
      const int32_t last = seq.kv_state().blocks(BlockType::SWA).back().id();
      const Tensors previous{caches[14].get_swa_cache()[last],
                             caches[14].get_compress_kv_state()[last],
                             caches[14].get_compress_score_state()[last]};
      Tensors saved;
      fill_rows(previous, kBlockSize - 1, 41);
      compare_rows(previous, kBlockSize - 1, saved);
      // C1 still fits on its mapped page. Leave just two pages for the
      // three C2 sources and retry the same pair after the failed growth.
      const auto held = pool_.allocate_pages_from_right(2);
      ASSERT_EQ(held.size(), 2u);
      EXPECT_FALSE(manager->allocate(&seq, kTokens + 1));
      pool_.release_reserved_pages(held);
      EXPECT_EQ(seq.kv_cache_tokens_num(), kTokens);
      EXPECT_EQ(seq.kv_state().num_blocks(BlockType::C1), 30u);
      EXPECT_EQ(seq.kv_state().num_blocks(BlockType::C2), 15u);
      ASSERT_EQ(seq.kv_state().blocks(BlockType::SWA).back().id(), last);
      compare_rows(previous, kBlockSize - 1, saved);
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), padding + 1);
      EXPECT_EQ(coordinator->get_worker_free_page_counts(),
                (std::vector<size_t>{4}));
      DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
          *coordinator);
    }
    for (size_t offset = 0; offset < 2; ++offset) {
      ASSERT_TRUE(manager->allocate(&seq, kTokens + offset + 1));
      Batch batch;
      batch.add(&seq, 1);
      const auto input = batch.prepare_forward_input(args);
      const auto& tables = input.input_params.multi_block_tables;
      ASSERT_EQ(tables.size(), 4u);
      const int32_t swa = tables[0][0][-1].item<int32_t>();
      const int32_t c1_id = tables[1][0][-1].item<int32_t>();
      const int32_t c2_id = tables[2][0][-1].item<int32_t>();
      ASSERT_EQ(c1_id, seq.kv_state().blocks(BlockType::C1).back().id());
      ASSERT_EQ(c2_id, seq.kv_state().blocks(BlockType::C2).back().id());
      const Tensors state{caches[14].get_compress_kv_state()[swa],
                          caches[14].get_compress_score_state()[swa],
                          caches[14].get_swa_cache()[swa]};
      const Tensors c1{candidate.get_k_cache()[c1_id],
                       candidate.get_index_cache()[c1_id]};
      if (offset == 0) {
        fill_rows(state, 0, 11);
        fill_rows(c1, 0, 21);
      }
      compare_rows(state, 0, state_reference_);
      if (offset == 1) {
        const Tensors c2{caches[2].get_k_cache()[c2_id],
                         caches[8].get_k_cache()[c2_id],
                         caches[14].get_k_cache()[c2_id],
                         caches[14].get_index_cache()[c2_id]};
        fill_rows(c1, 1, 22);
        fill_rows(c2, 0, 31);
        compare_rows(c2, 0, growth_reference_);
        manager->deallocate_without_cache(&seq);
      }
      compare_rows(c1, 0, prefix_reference_);
      if (use_vmm) {
        EXPECT_EQ(pool_.num_active() - pool_.num_available(), padding + 4);
      }
    }
    if (use_vmm) {
      EXPECT_EQ(pool_.num_active() - pool_.num_available(), padding);
      manager.reset();
      ASSERT_TRUE(
          coordinator->vmm_kv_page_allocator().unregister_model(kTarget));
      pool_.trim_idle();
      EXPECT_EQ(pool_.num_available(), pool_.num_active());
      EXPECT_EQ(pool_.num_committed(), elastic ? 0u : padding + 5);
      EXPECT_EQ(coordinator->get_worker_free_page_counts(),
                (std::vector<size_t>{padding + 5}));
    }
  }

  KVCacheEstimateOptions estimate_;
  size_t page_size_ = 0;

 private:
  const torch::Device device_{"npu:0"};
  WorkerMemoryResources& resources_ = WorkerMemoryResources::get_instance();
  PhysicalPagePool& pool_ = PhysicalPagePool::get_instance();
  KVCacheConfig& config_ = KVCacheConfig::get_instance();
  const KVCacheConfig saved_config_ = config_;
  const bool saved_weights_ = LoadConfig::get_instance().enable_vmm_weights();
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
  Tensors prefix_reference_;
  Tensors growth_reference_;
  Tensors state_reference_;
  Tensors private_state_reference_;
};

TEST_F(VmmCacheExecutionTest, DeepSeekV4ProRestoresCompressedHistory) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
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
  estimate_.max_seqs_per_batch = 1;
  estimate_.cache_size_in_bytes = 1024 * 1024 * 1024;
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_compressed(args, mode));
  }
}

TEST_F(VmmCacheExecutionTest, DeepSeekV4PinsWindowAndCompressor) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(2)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios({4, 128});
  estimate_.max_seqs_per_batch = 1;
  estimate_.max_tokens_per_chunk_for_prefill = 2 * kBlockSize;
  for (const bool elastic : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(run_window_wrap(args, elastic));
  }
}

TEST_F(VmmCacheExecutionTest, DeepSeekV41RestoresSourceCheckpoints) {
  const auto args = test::deepseek_v41_flash_args();
  estimate_.indexer_cache_dtype = "int8";
  estimate_.max_seqs_per_batch = 1;
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(restore_v41(args, mode));
  }
}

TEST_F(VmmCacheExecutionTest, DeepSeekV41FlashKeepsSourceHistoryAcrossChunks) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  const auto args = test::deepseek_v41_flash_args();
  estimate_.max_seqs_per_batch = 1;
  estimate_.enable_prefix_cache = false;
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_v41(args, mode));
  }
}

ModelArgs glm_dsa_args() {
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .n_layers(2)
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(192)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .index_n_heads(32)
      .index_head_dim(128)
      .index_topk(2048)
      .index_topk_pattern("FS");
  return args;
}

TEST_F(VmmCacheExecutionTest, GlmDsaMapsPackedMlaRowsOnce) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  const auto args = glm_dsa_args();
  estimate_.kv_cache_dtype = "int8";
  estimate_.indexer_cache_dtype = "int8";
  estimate_.enable_prefix_cache = false;
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_packed_mla(args, mode));
  }
}

TEST_F(VmmCacheExecutionTest, Glm53SharesIndexAndMapsMtpTogether) {
  const auto args = glm_dsa_args();
  KVCachePlan plan;
  plan.capacity = KVCacheEstimator(args).estimate(estimate_);
  auto draft_args = args;
  draft_args.model_type("glm_moe_dsa_mtp").n_layers(1).index_topk_pattern("F");
  estimate_.cache_namespace = CacheNamespace::SPEC_DRAFT;
  plan.draft_capacity = KVCacheEstimator(draft_args).estimate(estimate_);
  // Per 64-wide RoPE page: 8 latent pages and 2 INDEX pages per owner.
  plan.capacity.n_blocks(2 * page_size_ / (kBlockSize * 64 * sizeof(uint16_t)));
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_prefix_reuse(
        args, plan, /*padding_pages=*/31, /*total_pages=*/62, mode));
  }
}

ModelArgs qwen38_args() {
  ModelArgs args;
  args.model_type("qwen3_5_text")
      .n_layers(4)
      .n_heads(24)
      .n_kv_heads(4)
      .head_dim(256)
      .full_attention_interval(4)
      .layer_types({"linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"})
      .linear_num_key_heads(16)
      .linear_num_value_heads(48)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32");
  return args;
}

TEST_F(VmmCacheExecutionTest, Qwen38MapsRecurrentSlotsIndependently) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  const auto args = qwen38_args();
  estimate_.world_size = 2;
  KVCachePlan plan;
  plan.capacity = KVCacheEstimator(args).estimate(estimate_);
  // One TP2 rank owns two KV heads in the full-attention layer.
  plan.capacity.n_blocks(2 * page_size_ /
                         (kBlockSize * 2 * 256 * sizeof(uint16_t)));
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_prefix_reuse(
        args, plan, /*padding_pages=*/8, /*total_pages=*/16, mode));
  }
  // Rebuild a cold prefix after wakeup and compare the restored checkpoint
  // and private output against the same static execution.
  for (const Placement mode : {Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_prefix_reuse(args,
                                             plan,
                                             /*padding_pages=*/8,
                                             /*total_pages=*/16,
                                             mode,
                                             /*weight_pages=*/2));
  }
}

TEST_F(VmmCacheExecutionTest, GlmNextRestoresPrivateKdaSlots) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  ModelArgs args;
  args.model_type("glm5_next")
      .n_layers(4)
      .enable_mla(true)
      .n_heads(8)
      .head_dim(192)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .index_n_heads(32)
      .index_head_dim(128)
      .index_topk(2048)
      .layer_types({"linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "deepseek_sparse_attention"})
      .linear_num_key_heads(24)
      .linear_num_value_heads(24)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32");
  KVCachePlan plan;
  plan.capacity = KVCacheEstimator(args).estimate(estimate_);
  // Block 16 crosses the latent page. RoPE and INDEX stay on page zero.
  plan.capacity.n_blocks(32);
  for (const Placement mode :
       {Placement::STATIC, Placement::FIXED, Placement::ELASTIC}) {
    ASSERT_NO_FATAL_FAILURE(run_prefix_reuse(args,
                                             plan,
                                             /*padding_pages=*/9,
                                             /*total_pages=*/16,
                                             mode));
  }
}

TEST_F(VmmCacheExecutionTest, DecodesWithoutOptionalCheckpointPages) {
  ASSERT_EQ(page_size_, 2u * 1024 * 1024);
  const auto args = qwen38_args();
  estimate_.world_size = 2;
  run_without_checkpoint_pages(args);
}

}  // namespace
}  // namespace xllm
