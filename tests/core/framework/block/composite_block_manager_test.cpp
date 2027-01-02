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

#include "core/kv_cache/block/composite_block_manager.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <thread>
#include <unordered_set>
#include <utility>

#include "core/framework/batch/batch.h"
#include "core/framework/batch/batch_state.h"
#include "core/framework/block/embedding_block_manager.h"
#include "core/framework/block/vmm_kv_block_manager.h"
#include "core/framework/model/model_args.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/block/static_kv_block_pool.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"
#include "core/util/utils.h"
#include "framework/block/grouped_cache_test_utils.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "framework/request/stopping_checker.h"
#include "framework/sampling/sampling_params.h"

namespace xllm {

namespace {

constexpr uint32_t kMaxTokensPerBatch = 1280;

// Base block_size = 128. Two BlockManagerImpl: compress_ratio 4 and 128.
// - Ratio 4: block_size = 128*4 = 512, num_blocks = base_num_blocks/4.
// - Ratio 128: block_size = 128*128 = 16384, num_blocks = base_num_blocks/128.
// Use base_num_blocks = 128*32 = 4096 so that ratio-4 has 1024 blocks,
// ratio-128 has 32 blocks (ratio-4 block count is 32x ratio-128).
BlockManager::Options MakeCompositeOptions(uint32_t base_num_blocks,
                                           uint32_t block_size,
                                           uint32_t window_size,
                                           uint32_t max_seqs_per_batch) {
  const uint32_t swa_blocks_per_seq =
      static_cast<uint32_t>(util::ceil_div<int64_t>(window_size, block_size));
  const uint32_t burst_blocks =
      (kMaxTokensPerBatch + block_size - 1) / block_size;
  const uint32_t swa_num_blocks = swa_blocks_per_seq * max_seqs_per_batch +
                                  burst_blocks + max_seqs_per_batch + 2;
  BlockManager::Options opts;
  opts.num_blocks(base_num_blocks)
      .block_size(block_size)
      .swa_blocks_per_seq(swa_blocks_per_seq)
      .swa_num_blocks(swa_num_blocks)
      .max_tokens_per_batch(kMaxTokensPerBatch)
      .max_seqs_per_batch(max_seqs_per_batch)
      .grouped_partitions(
          test::grouped_cache_partitions(block_size, window_size));
  return opts;
}

BlockManager::Options window_only_options(uint32_t num_blocks) {
  BlockManager::Options options;
  options.block_size(4)
      .swa_num_blocks(num_blocks)
      .swa_blocks_per_seq(2)
      .enable_prefix_cache(false)
      .grouped_partitions(test::grouped_cache_partitions(
          /*block_size=*/4, /*window_size=*/8, /*histories=*/{}));
  return options;
}

void set_swa_capacity_for_token_budget(BlockManager::Options* options,
                                       uint32_t max_tokens_per_batch) {
  const uint32_t block_size = options->block_size();
  const uint32_t burst_blocks =
      (max_tokens_per_batch + block_size - 1) / block_size;
  const uint32_t max_seqs = std::max(options->max_seqs_per_batch(), 1u);
  const uint32_t swa_num_blocks =
      options->swa_blocks_per_seq() * max_seqs + burst_blocks + max_seqs + 2;
  options->max_tokens_per_batch(max_tokens_per_batch)
      .swa_num_blocks(swa_num_blocks);
}

constexpr uint32_t kBaseBlockSize = 128;
constexpr uint32_t kCompressRatio4 = 4;
constexpr uint32_t kCompressRatio128 = 128;
// Sub-manager 1 (ratio 4): block_size = 128*4 = 512.
constexpr uint32_t kBlockSizeRatio4 = kBaseBlockSize * kCompressRatio4;
// Sub-manager 2 (ratio 128): block_size = 128*128 = 16384.
constexpr uint32_t kBlockSizeRatio128 = kBaseBlockSize * kCompressRatio128;

BlockManager::Options bounded_replay_options(uint32_t window_size) {
  auto opts = MakeCompositeOptions(/*base_num_blocks=*/128,
                                   kBaseBlockSize,
                                   window_size,
                                   /*max_seqs_per_batch=*/4);
  opts.grouped_partitions(test::grouped_cache_partitions(
      kBaseBlockSize, window_size, {{1, true}, {2, true}}));
  opts.enable_prefix_cache(true).num_speculative_tokens(5);
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(2)
      .compress_ratios({1, 2})
      .kv_source_layer_ids({0, 1})
      .enable_swa_bounded_replay(true);
  opts.cache_tables(
      CacheTableLayout(args).bind(opts.model_id(), opts.grouped_partitions()));
  return opts;
}

inline size_t CeilBlocks(size_t num_tokens, size_t block_size) {
  return (num_tokens + block_size - 1) / block_size;
}

inline size_t ExpectedSwaLogicalBlocks(size_t num_tokens) {
  return CeilBlocks(num_tokens, kBaseBlockSize);
}

// Creates a minimal Sequence for testing (same pattern as batch_test.cpp).
Sequence MakeTestSequence(size_t index,
                          const std::vector<int32_t>& prompt_token_ids,
                          const MMData& mm_data = {}) {
  // Sequence keeps non-owning pointers to these parameters after this helper
  // returns, so they must outlive every sequence created here.
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker = [] {
    StoppingChecker checker;
    checker.set_max_generated_tokens(256);
    return checker;
  }();
  SequenceParams seq_params;
  // Large enough to hold DSV4-scale prompts (>= a full C128 block = 16384
  // tokens). Individual tests can still use short prompts; sequence capacity
  // just has to bound `num_tokens + max_generated_tokens`.
  seq_params.seq_capacity = 65536;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  IncrementalDecoder decoder("", 1, false, false);
  return Sequence(index,
                  prompt_token_ids,
                  input_embedding,
                  mm_data,
                  std::move(decoder),
                  seq_params);
}

// Blocks are keyed by BlockType in the sequence KVCacheState, not by
// sub-manager index. These helpers read the three DSV4 groups by type so the
// tests stay independent of partition declaration order.
std::vector<Block> SwaBlocks(Sequence& seq) {
  const Slice<Block> s = seq.kv_state().blocks(BlockType::SWA);
  return std::vector<Block>(s.begin(), s.end());
}
std::vector<Block> C4Blocks(Sequence& seq) {
  const Slice<Block> s = seq.kv_state().blocks(BlockType::C4);
  return std::vector<Block>(s.begin(), s.end());
}
std::vector<Block> C128Blocks(Sequence& seq) {
  const Slice<Block> s = seq.kv_state().blocks(BlockType::C128);
  return std::vector<Block>(s.begin(), s.end());
}

// Supplies a small logical page pool without device mappings or RPCs.
constexpr size_t kVmmBlockBytes = 16;
constexpr char kHistoryPlanModel[] = "history-plan";
constexpr char kPrefixCacheModel[] = "prefix-cache";
constexpr char kInjectedCacheModel[] = "injected-cache";

class TestVmmKVPageAllocator final : public VmmKVPageAllocator {
 public:
  explicit TestVmmKVPageAllocator(int32_t dp_size, size_t max_pages_per_dp = 1)
      : allocated_pages_(dp_size),
        admission_page_limits_(dp_size, 0),
        max_pages_per_dp_(max_pages_per_dp) {}

  void set_admission_page_limit(int32_t dp_rank, size_t page_limit) {
    admission_page_limits_.at(dp_rank) = page_limit;
  }

  bool is_initialized() const override { return true; }
  void start_prealloc_thread(const std::string& /*model_id*/) override {
    ++prealloc_starts;
  }

  std::optional<VmmKVPageBatch> reserve_kv_cache_pages(
      const std::string& model_id,
      int32_t dp_rank,
      size_t count) override {
    if (before_allocate) {
      before_allocate();
    }
    allocation_requests.emplace_back(model_id, dp_rank);
    if (count > max_pages_per_dp_ - allocated_pages_.at(dp_rank).size()) {
      return std::nullopt;
    }
    VmmKVPageBatch batch;
    for (int64_t id = 0; batch.page_ids.size() < count; ++id) {
      if (allocated_pages_.at(dp_rank).insert(id).second) {
        batch.page_ids.push_back(id);
      }
    }
    return batch;
  }

  void free_kv_cache_pages(
      const std::string& model_id,
      int32_t dp_rank,
      const std::vector<int64_t>& virtual_page_ids) override {
    if (before_free) {
      before_free();
    }
    for (const int64_t page_id : virtual_page_ids) {
      EXPECT_EQ(allocated_pages_.at(dp_rank).erase(page_id), 1u);
      released_pages.emplace_back(model_id, dp_rank);
    }
  }

  // Apply the backing limit independently of logical ID availability.
  bool reserve_blocks(const std::string&,
                      std::vector<VmmKVBlocks> ranks) override {
    for (const auto& [partition, ids] : ranks.at(0)) {
      if (std::ranges::any_of(
              ids, [this](int32_t id) { return id > last_backed_id; })) {
        return false;
      }
    }
    for (const auto& [partition, ids] : ranks.at(0)) {
      auto& active = mapped[partition.cache_namespace][partition.ordinal];
      active.insert(ids.begin(), ids.end());
    }
    return true;
  }

  bool release_blocks(const std::string&,
                      std::vector<VmmKVBlocks> ranks) override {
    for (const auto& [partition, ids] : ranks.at(0)) {
      auto& active = mapped[partition.cache_namespace][partition.ordinal];
      for (const int32_t id : ids) {
        active.erase(id);
      }
    }
    return true;
  }

  int32_t last_backed_id = 0;
  std::map<CacheNamespace, std::map<uint32_t, std::unordered_set<int32_t>>>
      mapped;

  void trim_kv_cache(const std::string& /*model_id*/,
                     int32_t /*dp_rank*/) override {}

  VmmKVPageCapacity page_capacity(const std::string& /*model_id*/,
                                  int32_t dp_rank) const override {
    if (before_available) {
      before_available();
    }
    const size_t inuse_pages = allocated_pages_.at(dp_rank).size();
    const size_t page_limit = admission_page_limits_.at(dp_rank);
    const size_t available = page_limit - std::min(page_limit, inuse_pages);
    return {.unmapped_virtual_pages = max_pages_per_dp_ - inuse_pages,
            .available_physical_pages = available * 4,
            .physical_pages_per_virtual_page = 4};
  }

  size_t get_num_inuse_virt_pages(const std::string& /*model_id*/,
                                  int32_t dp_rank) const override {
    return allocated_pages_.at(dp_rank).size();
  }
  size_t get_num_reserved_virt_pages(const std::string& /*model_id*/,
                                     int32_t dp_rank) const override {
    return allocated_pages_.at(dp_rank).empty() ? 1 : 0;
  }
  int64_t get_virt_page_id(int64_t block_id,
                           size_t block_memory_size) const override {
    return block_id * static_cast<int64_t>(block_memory_size) /
           static_cast<int64_t>(page_size());
  }
  size_t page_size() const override { return 64; }
  size_t phy_pages_per_virt_page(
      const std::string& /*model_id*/) const override {
    return 4;
  }

  int32_t prealloc_starts = 0;
  std::vector<std::pair<std::string, int32_t>> allocation_requests;
  std::vector<std::pair<std::string, int32_t>> released_pages;
  std::function<void()> before_allocate;
  std::function<void()> before_free;
  std::function<void()> before_available;

 private:
  std::vector<std::set<int64_t>> allocated_pages_;
  std::vector<size_t> admission_page_limits_;
  size_t max_pages_per_dp_;
};

std::unique_ptr<VmmKVBlockManager> make_vmm_prefix_manager(
    TestVmmKVPageAllocator& allocator) {
  BlockManager::Options options;
  options.num_blocks(/*value=*/16).block_size(/*value=*/4);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kPrefixCacheModel);
  return std::make_unique<VmmKVBlockManager>(options, allocator, /*dp_rank=*/0);
}

}  // namespace

TEST(CompositeBlockManagerTest, ExplicitHostAllocationNeverPublishesProgress) {
  BlockManager::Options options;
  options.num_blocks(16).block_size(4).enable_host_offload(true);
  CompositeBlockManager device(build_composite_partitions(options), options);
  auto host_leaves = build_composite_partitions(options);
  host_leaves.begin()->second.participates_in_admission = false;
  CompositeBlockManager host(
      std::move(host_leaves), options, CompositeBlockManager::CacheTier::HOST);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(device.allocate_sequence(&sequence, 9));
  sequence.kv_state().set_kv_cache_tokens_num(8);
  const int32_t device_id = sequence.kv_state().blocks(BlockType::KV)[0].id();

  ASSERT_TRUE(host.allocate_sequence(&sequence, 9));
  EXPECT_EQ(host.num_total_blocks(), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::KV), 0u);
  for (const Block& block : sequence.host_kv_state().blocks(BlockType::KV)) {
    EXPECT_EQ(block.ref_count(), 1u);
  }
  host.publish_prefix(&sequence, 8);
  host.publish_prefix(&sequence);
  EXPECT_EQ(host.leaf_of(BlockType::KV)->num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(device.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::KV), 0u);
  for (const Block& block : sequence.kv_state().blocks(BlockType::KV)) {
    EXPECT_EQ(block.ref_count(), 1u);
  }
  for (const Block& block : sequence.host_kv_state().blocks(BlockType::KV)) {
    EXPECT_EQ(block.ref_count(), 1u);
  }

  host.deallocate_for_sequence(&sequence);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::KV), 3u);
  sequence.host_kv_state().reset();
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV)[0].id(), device_id);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 8u);
  EXPECT_EQ(host.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(host.leaf_of(BlockType::KV)->num_used_blocks(), 0u);
  device.deallocate_for_sequence(&sequence);
  sequence.reset();
  EXPECT_EQ(device.num_blocks_in_prefix_cache(), 2u);
}

TEST(CompositeBlockManagerTest, ExplicitPublicationEnablesHostOnlySharedMatch) {
  BlockManager::Options options;
  options.num_blocks(16).block_size(4).enable_host_offload(true);
  CompositeBlockManager host(build_composite_partitions(options),
                             options,
                             CompositeBlockManager::CacheTier::HOST);
  Sequence source = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(host.allocate_sequence(&source, 8));
  const Slice<XXH3Key> source_hashes =
      source.block_hashes(options.block_size());
  auto& blocks = *source.host_kv_state().mutable_blocks(BlockType::KV);
  for (size_t index = 0; index < blocks.size(); ++index) {
    blocks[index].set_hash_value(source_hashes[index].data);
  }
  host.leaf_of(BlockType::KV)->cache(blocks);
  EXPECT_EQ(host.num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(source.host_kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 0u);
  for (const Block& block : blocks) {
    EXPECT_EQ(block.ref_count(), 2u);
  }

  Sequence hit = MakeTestSequence(1, std::vector<int32_t>(9, 7));
  host.allocate_shared_for_sequence(&hit);
  EXPECT_EQ(hit.host_kv_state().kv_cache_tokens_num(), 8u);
  EXPECT_EQ(hit.host_kv_state().num_cached_blocks(BlockType::KV), 2u);
  EXPECT_TRUE(hit.host_kv_state().prefix_cache_matched());
  EXPECT_FALSE(hit.kv_state().has_any_blocks());
  EXPECT_FALSE(hit.kv_state().prefix_cache_matched());
  host.deallocate_for_sequence(&hit);
  hit.host_kv_state().reset();

  Sequence exact = MakeTestSequence(2, std::vector<int32_t>(8, 7));
  host.allocate_shared_for_sequence(&exact);
  EXPECT_EQ(exact.host_kv_state().kv_cache_tokens_num(), 4u);
  EXPECT_EQ(exact.host_kv_state().num_cached_blocks(BlockType::KV), 1u);
  host.deallocate_for_sequence(&exact);
  exact.host_kv_state().reset();
  host.deallocate_for_sequence(&source);
  source.host_kv_state().reset();
  EXPECT_EQ(host.leaf_of(BlockType::KV)->num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest, FailedHostGrowthRollsBackAllStagedLeaves) {
  BlockManager::Options options = MakeCompositeOptions(4096, 128, 128, 4);
  options.enable_prefix_cache(true).enable_host_offload(true);
  CompositeBlockManager device(build_composite_partitions(options), options);
  CompositeBlockManager host(build_composite_partitions(options),
                             options,
                             CompositeBlockManager::CacheTier::HOST);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(129, 7));
  ASSERT_TRUE(device.allocate_sequence(&sequence, 128));
  const int32_t device_id = sequence.kv_state().blocks(BlockType::C4)[0].id();
  BlockManager* c128 = host.leaf_of(BlockType::C128);
  auto held_blocks = c128->allocate(c128->num_free_blocks());
  std::map<CachePartitionId, size_t> used_before;
  for (const auto& [id, entry] : host.partition_entries()) {
    used_before.emplace(id, entry.leaf->num_used_blocks());
  }

  EXPECT_FALSE(host.allocate_sequence(&sequence, 128));
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::C4)[0].id(), device_id);
  for (const auto& [id, entry] : host.partition_entries()) {
    EXPECT_EQ(entry.leaf->num_used_blocks(), used_before.at(id));
  }
  Block::release(std::move(held_blocks));
  ASSERT_TRUE(host.allocate_sequence(&sequence, 128));
  for (const auto& [id, entry] : host.partition_entries()) {
    EXPECT_EQ(sequence.host_kv_state().blocks(id)[0].ref_count(), 1u);
  }
  host.deallocate_for_sequence(&sequence);
  sequence.host_kv_state().reset();
  device.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST(CompositeBlockManagerTest, HostWindowReleaseUsesSequenceProgress) {
  BlockManager::Options options = MakeCompositeOptions(4096, 128, 128, 4);
  options.enable_prefix_cache(true);
  CompositeBlockManager device(build_composite_partitions(options), options);
  CompositeBlockManager host(build_composite_partitions(options),
                             options,
                             CompositeBlockManager::CacheTier::HOST);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(1025, 7));
  ASSERT_TRUE(device.allocate_sequence(&sequence, 1024));
  ASSERT_TRUE(host.allocate_sequence(&sequence, 1024));
  sequence.kv_state().set_kv_cache_tokens_num(1024);
  host.release_out_of_window_for_sequence(&sequence);
  const Slice<Block> host_swa = sequence.host_kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(host_swa.size(), 8u);
  for (size_t index = 0; index + 1 < host_swa.size(); ++index) {
    EXPECT_FALSE(host_swa[index].is_valid());
    EXPECT_TRUE(sequence.kv_state().blocks(BlockType::SWA)[index].is_valid());
  }
  EXPECT_TRUE(host_swa.back().is_valid());
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(host.num_blocks_in_prefix_cache(), 0u);
  host.deallocate_for_sequence(&sequence);
  sequence.host_kv_state().reset();
  device.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST(CompositeBlockManagerTest, ExplicitDeviceStatePreservesEmbeddingDispatch) {
  BlockManager::Options options;
  options.num_blocks(16).block_size(128);
  auto leaves = build_composite_partitions(options);
  auto embedding = std::make_unique<EmbeddingBlockManager>(/*num_blocks=*/4);
  const auto embedding_partition_id = embedding->partition_id();
  leaves.emplace(
      embedding_partition_id,
      CompositeBlockManager::LeafEntry{.leaf = std::move(embedding),
                                       .participates_in_admission = false,
                                       .legacy_type = BlockType::EMBEDDING});
  CompositeBlockManager manager(std::move(leaves), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(1025, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 128));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::EMBEDDING), 1u);
  const int32_t embedding_id =
      sequence.kv_state().blocks(BlockType::EMBEDDING)[0].id();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 1024));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::EMBEDDING), 1u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::EMBEDDING)[0].id(),
            embedding_id);
  manager.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST(CompositeBlockManagerTest, AllocateForSequence_SingleSeq) {
  const uint32_t base_block_size = kBaseBlockSize;
  const uint32_t base_num_blocks = 4096;  // ratio-4: 1024 blocks, ratio-128: 32
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, base_block_size, window_size, max_seqs_per_batch);

  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(1024, 1));
  const size_t num_tokens = 1024;

  EXPECT_TRUE(manager.allocate_sequence(&seq, num_tokens));

  const std::vector<Block> swa = SwaBlocks(seq);
  const std::vector<Block> c4 = C4Blocks(seq);
  const std::vector<Block> c128 = C128Blocks(seq);

  // SlidingWindow group: logical block count follows sequence length.
  EXPECT_EQ(swa.size(), ExpectedSwaLogicalBlocks(num_tokens));
  for (const auto& b : swa) {
    EXPECT_TRUE(b.is_valid());
    EXPECT_EQ(b.size(), base_block_size);
  }

  // BlockManagerImpl compress_ratio 4, block_size=128*4=512.
  const size_t expected_blocks_1 = CeilBlocks(num_tokens, kBlockSizeRatio4);
  EXPECT_EQ(c4.size(), expected_blocks_1);
  for (const auto& b : c4) {
    EXPECT_TRUE(b.is_valid());
    EXPECT_EQ(b.size(), kBlockSizeRatio4);
  }

  // BlockManagerImpl compress_ratio 128, block_size=128*128=16384.
  const size_t expected_blocks_2 = CeilBlocks(num_tokens, kBlockSizeRatio128);
  EXPECT_EQ(c128.size(), expected_blocks_2);
  for (const auto& b : c128) {
    EXPECT_TRUE(b.is_valid());
    EXPECT_EQ(b.size(), kBlockSizeRatio128);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, AllocateForSequence_DifferentBatchSeqs) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;
  const uint32_t sliding_window_blocks_per_sequence = static_cast<uint32_t>(
      util::ceil_div<int64_t>(window_size, kBaseBlockSize));

  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  // Seq1: 1024 tokens. Ratio 4: ceil(1024/512)=2; ratio 128:
  // ceil(1024/16384)=1.
  Sequence seq1 = MakeTestSequence(0, std::vector<int32_t>(1024, 1));
  EXPECT_TRUE(manager.allocate_sequence(&seq1, 1024));
  const std::vector<Block> s1_swa = SwaBlocks(seq1);
  const std::vector<Block> s1_c4 = C4Blocks(seq1);
  const std::vector<Block> s1_c128 = C128Blocks(seq1);
  EXPECT_EQ(s1_swa.size(), ExpectedSwaLogicalBlocks(1024));
  EXPECT_EQ(s1_c4.size(), CeilBlocks(1024, kBlockSizeRatio4));
  EXPECT_EQ(s1_c128.size(), CeilBlocks(1024, kBlockSizeRatio128));

  // Seq2: 1400 tokens. Ratio 4: ceil(1400/512)=3; ratio 128:
  // ceil(1400/16384)=1. Keep total SWA logical blocks within the dynamic
  // pool budget derived from max_tokens_per_batch.
  Sequence seq2 = MakeTestSequence(1, std::vector<int32_t>(1400, 1));
  EXPECT_TRUE(manager.allocate_sequence(&seq2, 1400));
  const std::vector<Block> s2_swa = SwaBlocks(seq2);
  const std::vector<Block> s2_c4 = C4Blocks(seq2);
  const std::vector<Block> s2_c128 = C128Blocks(seq2);
  EXPECT_EQ(s2_swa.size(), ExpectedSwaLogicalBlocks(1400));
  EXPECT_EQ(s2_c4.size(), CeilBlocks(1400, kBlockSizeRatio4));
  EXPECT_EQ(s2_c128.size(), CeilBlocks(1400, kBlockSizeRatio128));

  // Blocks allocated to different seqs must not overlap (distinct block ids).
  std::set<int32_t> ids1_0, ids1_1, ids1_2, ids2_0, ids2_1, ids2_2;
  for (const auto& b : s1_swa) ids1_0.insert(b.id());
  for (const auto& b : s1_c4) ids1_1.insert(b.id());
  for (const auto& b : s1_c128) ids1_2.insert(b.id());
  for (const auto& b : s2_swa) ids2_0.insert(b.id());
  for (const auto& b : s2_c4) ids2_1.insert(b.id());
  for (const auto& b : s2_c128) ids2_2.insert(b.id());
  for (int32_t id : ids1_0) EXPECT_EQ(ids2_0.count(id), 0u);
  for (int32_t id : ids1_1) EXPECT_EQ(ids2_1.count(id), 0u);
  for (int32_t id : ids1_2) EXPECT_EQ(ids2_2.count(id), 0u);
  const int32_t max_swa_block_id =
      sliding_window_blocks_per_sequence * max_seqs_per_batch +
      CeilBlocks(kMaxTokensPerBatch, kBaseBlockSize) + max_seqs_per_batch + 1;
  for (int32_t id : ids1_0) EXPECT_LE(id, max_swa_block_id);
  for (int32_t id : ids2_0) EXPECT_LE(id, max_swa_block_id);

  manager.deallocate_for_sequence(&seq1);
  manager.deallocate_for_sequence(&seq2);
}

TEST(CompositeBlockManagerTest, AllocateForSequence_GrowSameSeq) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, {1, 2, 3});
  // 600 tokens: ratio 4 needs ceil(600/512)=2 blocks, ratio 128 needs 1 block.
  EXPECT_TRUE(manager.allocate_sequence(&seq, 600));
  EXPECT_EQ(SwaBlocks(seq).size(), ExpectedSwaLogicalBlocks(600));
  EXPECT_EQ(C4Blocks(seq).size(), CeilBlocks(600, kBlockSizeRatio4));
  EXPECT_EQ(C128Blocks(seq).size(), CeilBlocks(600, kBlockSizeRatio128));

  // Grow to 1200 tokens: ratio 4 needs 3 blocks, ratio 128 still 1 block.
  EXPECT_TRUE(manager.allocate_sequence(&seq, 1200));
  EXPECT_EQ(SwaBlocks(seq).size(), ExpectedSwaLogicalBlocks(1200));
  EXPECT_EQ(C4Blocks(seq).size(), CeilBlocks(1200, kBlockSizeRatio4));
  EXPECT_EQ(C128Blocks(seq).size(), CeilBlocks(1200, kBlockSizeRatio128));

  // No growth: still 1200 tokens, block counts unchanged.
  EXPECT_TRUE(manager.allocate_sequence(&seq, 1200));
  EXPECT_EQ(C4Blocks(seq).size(), CeilBlocks(1200, kBlockSizeRatio4));
  EXPECT_EQ(C128Blocks(seq).size(), CeilBlocks(1200, kBlockSizeRatio128));

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, AllocateContinuesAfterSatisfiedTokenManager) {
  BlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, 128, 4);
  opts.grouped_partitions(test::grouped_cache_partitions(
      kBaseBlockSize, 128, {{128, true}, {4, true}}));
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  EXPECT_TRUE(manager.allocate_sequence(&seq, 1024));
  EXPECT_EQ(C128Blocks(seq).size(), CeilBlocks(1024, kBlockSizeRatio128));
  EXPECT_EQ(C4Blocks(seq).size(), CeilBlocks(1024, kBlockSizeRatio4));

  EXPECT_TRUE(manager.allocate_sequence(&seq, 1500));
  EXPECT_EQ(C128Blocks(seq).size(), CeilBlocks(1500, kBlockSizeRatio128));
  EXPECT_EQ(C4Blocks(seq).size(), CeilBlocks(1500, kBlockSizeRatio4));

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, AllocateForSequence_NullSeqReturnsFalse) {
  BlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, 128, 4);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);
  EXPECT_FALSE(manager.allocate_sequence(nullptr, 10));
}

TEST(CompositeBlockManagerTest, FailedGrowthRollsBackNewBlocks) {
  BlockManager::Options opts = MakeCompositeOptions(/*base_num_blocks=*/256,
                                                    kBaseBlockSize,
                                                    /*window_size=*/12,
                                                    /*max_seqs_per_batch=*/4);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  ASSERT_TRUE(manager.allocate_sequence(&seq, 1024));
  const size_t used_before = manager.num_used_blocks();
  const std::vector<Block> before_swa = SwaBlocks(seq);
  const size_t swa_blocks_before = before_swa.size();
  const size_t c4_blocks_before = C4Blocks(seq).size();
  const size_t c128_blocks_before = C128Blocks(seq).size();
  std::vector<int32_t> swa_ids_before;
  swa_ids_before.reserve(before_swa.size());
  for (const auto& block : before_swa) {
    ASSERT_TRUE(block.is_valid());
    swa_ids_before.push_back(block.id());
  }
  seq.kv_state().incr_kv_cache_tokens_num(1024);

  EXPECT_FALSE(manager.allocate_sequence(&seq, 4096));
  EXPECT_EQ(manager.num_used_blocks(), used_before);

  const std::vector<Block> after_swa = SwaBlocks(seq);
  EXPECT_EQ(after_swa.size(), swa_blocks_before);
  EXPECT_EQ(C4Blocks(seq).size(), c4_blocks_before);
  EXPECT_EQ(C128Blocks(seq).size(), c128_blocks_before);
  ASSERT_EQ(after_swa.size(), swa_ids_before.size());
  for (size_t i = 0; i < after_swa.size(); ++i) {
    EXPECT_TRUE(after_swa[i].is_valid());
    EXPECT_EQ(after_swa[i].id(), swa_ids_before[i]);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, DeallocateToleratesRolledBackEmptySequence) {
  BlockManager::Options opts = MakeCompositeOptions(/*base_num_blocks=*/128,
                                                    kBaseBlockSize,
                                                    /*window_size=*/12,
                                                    /*max_seqs_per_batch=*/4);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});

  EXPECT_FALSE(manager.allocate_sequence(&seq, 4096));
  EXPECT_NO_FATAL_FAILURE(manager.deallocate_for_sequence(&seq));
  EXPECT_FALSE(seq.kv_state().has_multi_block_export());
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

// Verifies that when seq token count increases, CompositeBlockManager correctly
// adds blocks (only appends new blocks; existing block ids are preserved).
TEST(CompositeBlockManagerTest, TokenIncrease_AddsBlocksIncrementally) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  std::vector<size_t> token_steps = {100, 600, 1200, 2000, 2400};

  std::vector<std::set<int32_t>> prev_ids_1;
  std::vector<std::set<int32_t>> prev_ids_2;

  for (size_t num_tokens : token_steps) {
    EXPECT_TRUE(manager.allocate_sequence(&seq, num_tokens));

    const std::vector<Block> c4 = C4Blocks(seq);
    const std::vector<Block> c128 = C128Blocks(seq);

    const size_t expect_1 = CeilBlocks(num_tokens, kBlockSizeRatio4);
    const size_t expect_2 = CeilBlocks(num_tokens, kBlockSizeRatio128);
    EXPECT_EQ(c4.size(), expect_1)
        << "num_tokens=" << num_tokens << " C4 block count";
    EXPECT_EQ(c128.size(), expect_2)
        << "num_tokens=" << num_tokens << " C128 block count";

    // Check that previously allocated block ids are still present (only
    // append).
    std::set<int32_t> ids_1, ids_2;
    for (const auto& b : c4) ids_1.insert(b.id());
    for (const auto& b : c128) ids_2.insert(b.id());
    for (const auto& prev : prev_ids_1) {
      for (int32_t id : prev) EXPECT_GT(ids_1.count(id), 0u);
    }
    for (const auto& prev : prev_ids_2) {
      for (int32_t id : prev) EXPECT_GT(ids_2.count(id), 0u);
    }
    prev_ids_1.push_back(ids_1);
    prev_ids_2.push_back(ids_2);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, SlidingWindowReleasesSkippedPhysicalBlocks) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t sliding_window_blocks_per_sequence = 3;
  const uint32_t window_size =
      sliding_window_blocks_per_sequence * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;

  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  const size_t window_tokens =
      static_cast<size_t>(sliding_window_blocks_per_sequence) * kBaseBlockSize;

  EXPECT_TRUE(manager.allocate_sequence(&seq, window_tokens));
  const std::vector<Block> initial = SwaBlocks(seq);
  ASSERT_EQ(initial.size(), sliding_window_blocks_per_sequence);
  seq.kv_state().incr_kv_cache_tokens_num(window_tokens);

  std::vector<int32_t> initial_ids;
  initial_ids.reserve(initial.size());
  for (const auto& block : initial) {
    initial_ids.push_back(block.id());
  }

  EXPECT_TRUE(
      manager.allocate_sequence(&seq, window_tokens + 2 * kBaseBlockSize));
  const std::vector<Block> boundary = SwaBlocks(seq);
  ASSERT_EQ(boundary.size(), sliding_window_blocks_per_sequence + 2);
  for (size_t i = 0; i < initial_ids.size(); ++i) {
    EXPECT_EQ(boundary[i].id(), initial_ids[i]);
  }
  seq.kv_state().incr_kv_cache_tokens_num(2 * kBaseBlockSize);

  EXPECT_TRUE(
      manager.allocate_sequence(&seq, window_tokens + 3 * kBaseBlockSize));
  const std::vector<Block> exceeded = SwaBlocks(seq);
  ASSERT_EQ(exceeded.size(), sliding_window_blocks_per_sequence + 3);
  EXPECT_FALSE(exceeded[0].is_valid());
  EXPECT_FALSE(exceeded[1].is_valid());
  EXPECT_EQ(exceeded[0].id(), -1);
  EXPECT_EQ(exceeded[1].id(), -1);
  for (size_t i = 2; i < initial_ids.size(); ++i) {
    EXPECT_EQ(exceeded[i].id(), initial_ids[i]);
  }
  for (size_t i = initial_ids.size(); i < exceeded.size(); ++i) {
    EXPECT_TRUE(exceeded[i].is_valid());
  }

  manager.deallocate_for_sequence(&seq);
}

// Finding 3 regression: composite capacity stats must report a single admission
// leaf's raw block count (the smallest-block-size one = C4 here), NOT a min/sum
// mix across C4+C128. C128's raw count (32) must never define pool capacity,
// otherwise schedulers (which read num_free * block_size() as base tokens)
// badly under-estimate capacity.
TEST(CompositeBlockManagerTest, CapacityStatsUseFinestAdmissionLeaf) {
  // base_num_blocks=4096 -> C4: 4096/4=1024 blocks (bs=512);
  //                         C128: 4096/128=32 blocks (bs=16384).
  BlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, 128, 4);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  // num_total_blocks must equal the C4 leaf's total (1024 - padding), i.e. far
  // larger than C128's 32. Assert it is well above the C128 count so a min/sum
  // regression (which would yield ~32 or 1024+32) is caught.
  const size_t total = manager.num_total_blocks();
  EXPECT_GT(total, 900u);   // C4 ~1023, not C128's ~31
  EXPECT_LT(total, 1100u);  // not C4+C128 sum territory either

  // Free (no sequence yet) equals total; used is 0.
  EXPECT_EQ(manager.num_free_blocks(), total);
  EXPECT_EQ(manager.num_used_blocks(), 0u);

  // After allocating one sequence, used reflects ONLY the C4 leaf (capacity
  // leaf), not a C4+C128 sum.
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(1024, 1));
  ASSERT_TRUE(manager.allocate_sequence(&seq, 1024));
  const size_t c4_used = C4Blocks(seq).size();  // capacity leaf's used count
  EXPECT_EQ(manager.num_used_blocks(), c4_used);
  EXPECT_EQ(manager.num_free_blocks(), total - c4_used);

  manager.deallocate_for_sequence(&seq);
}

// DSV4 prefix cache: a fresh sequence with the same prompt as a previously
// released sequence should mount shared blocks from all three prefix-cache
// leaves (SWA / C4 / C128). The composite takes the cross-leaf min hit length
// clamped to a C128 block, so the prompt has to span at least one C128 block
// (128 * base = 16384 tokens) for the hit to be non-trivial. Uses a 2*C128
// prompt so we get a meaningful hit even after the exact-repeat pop.
TEST(CompositeBlockManagerTest, Dsv4PrefixCacheHitOnRepeatedPrefix) {
  const uint32_t base_num_blocks = 4096;
  // Sliding window covers a couple C128 blocks worth of tokens so the SWA
  // tail-continuity check has room to succeed even after the exact-repeat pop.
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  // max_tokens_per_batch has to accommodate the prompt so allocate_sequence
  // does not exceed the SWA burst budget.
  set_swa_capacity_for_token_budget(&opts, 3 * kBlockSizeRatio128);
  ASSERT_TRUE(opts.enable_prefix_cache());
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  // First sequence: a 2*C128 prompt (32768 tokens) so both C4 and C128 have
  // multiple full blocks worth of cacheable prefix. Mark all tokens as
  // forwarded so the pre-grow hook (fired during the NEXT allocate) has data
  // to insert -- and we drive one extra allocate to trigger it explicitly.
  const size_t num_tokens = 2 * kBlockSizeRatio128;
  const std::vector<int32_t> prompt(num_tokens, 7);
  Sequence seq_first = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq_first, num_tokens));
  seq_first.kv_state().incr_kv_cache_tokens_num(num_tokens);
  // deallocate_for_sequence runs the pre-grow hook once more (via
  // publish_prefix's fan-out), flushing the residual full blocks.
  manager.deallocate_for_sequence(&seq_first);
  seq_first.reset();

  // The prefix cache under SWA / C4 / C128 should now hold the prompt's full
  // blocks. On a second sequence with the same prompt, admission mounts from
  // all three leaves and pins kv_cache_tokens_num to the safe min hit.
  Sequence seq_hit = MakeTestSequence(1, prompt);
  manager.allocate_shared_for_sequence(&seq_hit);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::C4), 0u);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::C128), 0u);
  const size_t kv_tokens = seq_hit.kv_state().kv_cache_tokens_num();
  EXPECT_GT(kv_tokens, 0u);
  EXPECT_LT(kv_tokens, num_tokens);  // exact-repeat pop kept at least one c128
  EXPECT_EQ(kv_tokens % kBlockSizeRatio128, 0u)
      << "safe_hit_tokens must be a multiple of the C128 block stride";
  // SWA vector length matches safe_hit / base and the tail carries valid
  // blocks.
  const std::vector<Block> hit_swa = SwaBlocks(seq_hit);
  EXPECT_EQ(hit_swa.size(), kv_tokens / kBaseBlockSize);
  EXPECT_TRUE(hit_swa.back().is_valid());

  manager.deallocate_for_sequence(&seq_hit);
}

// DSV4 prefix cache: a fresh sequence with a completely different prompt should
// miss cleanly (no shared mount, kv_cache_tokens_num unchanged).
TEST(CompositeBlockManagerTest, Dsv4PrefixCacheMissCleanly) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 3 * kBlockSizeRatio128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t num_tokens = 2 * kBlockSizeRatio128;
  const std::vector<int32_t> prompt_a(num_tokens, 7);
  Sequence seq_a = MakeTestSequence(0, prompt_a);
  ASSERT_TRUE(manager.allocate_sequence(&seq_a, num_tokens));
  seq_a.kv_state().incr_kv_cache_tokens_num(num_tokens);
  manager.deallocate_for_sequence(&seq_a);
  seq_a.reset();

  // A sequence with a totally different prompt should not share any block.
  std::vector<int32_t> prompt_b(num_tokens, 0);
  for (size_t i = 0; i < prompt_b.size(); ++i) {
    prompt_b[i] = static_cast<int32_t>(i + 100);
  }
  Sequence seq_b = MakeTestSequence(1, prompt_b);
  manager.allocate_shared_for_sequence(&seq_b);
  EXPECT_EQ(seq_b.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  EXPECT_EQ(seq_b.kv_state().shared_blocks_num(BlockType::C4), 0u);
  EXPECT_EQ(seq_b.kv_state().shared_blocks_num(BlockType::C128), 0u);
  EXPECT_EQ(seq_b.kv_state().kv_cache_tokens_num(), 0u);

  manager.deallocate_for_sequence(&seq_b);
}

TEST(CompositeBlockManagerTest, Dsv4PrefixCacheEvictsAtC128Capacity) {
  // C128 has four physical blocks and each prompt consumes two. The third
  // distinct prompt must evict the first prompt from both compressed leaves.
  const uint32_t base_num_blocks = 4 * kCompressRatio128;
  const uint32_t window_size = 4 * kBaseBlockSize;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, /*max_seqs_per_batch=*/1);
  set_swa_capacity_for_token_budget(&opts, 2 * kBlockSizeRatio128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t num_tokens = 2 * kBlockSizeRatio128;
  for (int32_t value : {11, 22, 33}) {
    Sequence seq =
        MakeTestSequence(value, std::vector<int32_t>(num_tokens, value));
    ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
    seq.kv_state().incr_kv_cache_tokens_num(num_tokens);
    manager.deallocate_for_sequence(&seq);
    seq.reset();
  }

  Sequence first = MakeTestSequence(99, std::vector<int32_t>(num_tokens, 11));
  manager.allocate_shared_for_sequence(&first);
  EXPECT_EQ(first.kv_state().shared_blocks_num(BlockType::C4), 0u);
  EXPECT_EQ(first.kv_state().shared_blocks_num(BlockType::C128), 0u);
  EXPECT_EQ(first.kv_state().kv_cache_tokens_num(), 0u);
  manager.deallocate_for_sequence(&first);
}

// SWA slid-out blocks should enter the prefix cache via the pre-grow hook (v2b:
// hook fires at every allocate_sequence, insertion is incremental and cached
// blocks survive slid-out release through the ref<=2u path). A follow-up
// sequence with the same prompt should hit those cached blocks.
TEST(CompositeBlockManagerTest, SlidingWindowSlidOutBlocksEnterPrefixCache) {
  const uint32_t base_num_blocks = 4096;
  // Window covers a small number of base blocks so slide-out happens quickly.
  const uint32_t sliding_window_blocks_per_sequence = 3;
  const uint32_t window_size =
      sliding_window_blocks_per_sequence * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 3 * kBlockSizeRatio128);
  ASSERT_TRUE(opts.enable_prefix_cache());
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  // Prompt spans two full C128 blocks so the min-across-leaves gate can
  // survive AND the exact-repeat pop (one c128 stride) still leaves shared
  // blocks behind. A single-c128 prompt would end up entirely popped.
  const size_t num_tokens = 2 * kBlockSizeRatio128;
  const std::vector<int32_t> prompt(num_tokens, 7);
  Sequence seq_first = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq_first, num_tokens));
  seq_first.kv_state().incr_kv_cache_tokens_num(num_tokens);
  // The SWA leaf should have released everything but the last window-sized
  // slab back to the pool (as invalid placeholders), and those blocks landed
  // in the prefix cache via the pre-grow hook before release.
  manager.deallocate_for_sequence(&seq_first);
  seq_first.reset();

  // A second sequence with the same prompt should hit the cached SWA tail.
  Sequence seq_hit = MakeTestSequence(1, prompt);
  manager.allocate_shared_for_sequence(&seq_hit);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::C4), 0u);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::C128), 0u);

  manager.deallocate_for_sequence(&seq_hit);
}

TEST(CompositeBlockManagerTest,
     SlidingWindowReclaimsUncachedBlockBeforeFullCacheUnit) {
  const uint32_t window_size = 2 * kBaseBlockSize;
  BlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.enable_prefix_cache(true).swa_num_blocks(
      /*three live blocks plus padding=*/4);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t first_chunk_tokens = 3 * kBaseBlockSize;
  const size_t second_chunk_tokens = 4 * kBaseBlockSize;
  Sequence seq =
      MakeTestSequence(0, std::vector<int32_t>(second_chunk_tokens, 7));

  ASSERT_TRUE(manager.allocate_sequence(&seq, first_chunk_tokens));
  BlockManager* swa_leaf = manager.leaf_of(BlockType::SWA);
  ASSERT_NE(swa_leaf, nullptr);
  EXPECT_EQ(swa_leaf->num_free_blocks(), 0u);

  seq.kv_state().incr_kv_cache_tokens_num(first_chunk_tokens);

  // The first block is outside the two-block window. No C128 cache unit is
  // complete yet, so the next growth releases it directly and reuses its
  // physical id without publishing a partial DSV4 prefix.
  ASSERT_TRUE(manager.allocate_sequence(&seq, second_chunk_tokens));
  const std::vector<Block> swa_blocks = SwaBlocks(seq);
  ASSERT_EQ(swa_blocks.size(), 4u);
  EXPECT_FALSE(swa_blocks.front().is_valid());
  EXPECT_TRUE(swa_blocks.back().is_valid());
  EXPECT_EQ(swa_leaf->num_free_blocks(), 0u);
  EXPECT_EQ(swa_leaf->num_blocks_in_prefix_cache(), 0u);

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, SlidingWindowPreservesSpeculativeHistory) {
  auto options = window_only_options(/*num_blocks=*/8);
  options.num_speculative_tokens(2);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager& leaf = *manager.leaf_of(BlockType::SWA);
  Sequence sequence =
      MakeTestSequence(/*index=*/0, std::vector<int32_t>(17, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/16));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::SWA), 4u);
  sequence.kv_state().set_kv_cache_tokens_num(/*num=*/12);
  manager.release_out_of_window_for_sequence(&sequence);
  EXPECT_EQ(leaf.num_used_blocks(), 4u);
  EXPECT_TRUE(sequence.kv_state().blocks(BlockType::SWA)[0].is_valid());

  // Progress can expire the first block without increasing logical capacity.
  sequence.kv_state().set_kv_cache_tokens_num(/*num=*/13);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/16));
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(blocks.size(), 4u);
  EXPECT_FALSE(blocks[0].is_valid());
  EXPECT_TRUE(blocks[1].is_valid());
  EXPECT_EQ(leaf.num_used_blocks(), 3u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 13u);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeBlockManagerTest, VirtualWindowWaitsForRollbackAndLastReader) {
  auto options = window_only_options(/*num_blocks=*/8);
  options.enable_vmm_kvcache(true).num_speculative_tokens(2);
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  allocator.last_backed_id = 4;
  CompositeBlockManager manager(
      build_composite_partitions(options, /*dp_rank=*/0, &allocator), options);
  manager.reserve_virtual_memory_padding_blocks();
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(20, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 16));
  auto& state = sequence.kv_state();
  const int32_t first = state.blocks(BlockType::SWA).front().id();
  const auto& mapped_window = allocator.mapped[CacheNamespace::MAIN].at(
      manager.leaf_of(BlockType::SWA)->partition_id().ordinal);
  const auto original = mapped_window;
  ASSERT_EQ(original.size(), 5u);

  // The first block is still needed if two speculative tokens are rejected.
  state.set_kv_cache_tokens_num(12);
  EXPECT_FALSE(manager.allocate_sequence(&sequence, 20));
  EXPECT_EQ(mapped_window, original);
  EXPECT_EQ(state.blocks(BlockType::SWA).front().id(), first);
  EXPECT_EQ(state.num_blocks(BlockType::SWA), 4u);

  {
    BatchState batch;
    batch.add(&sequence, 4);
    batch.prepare_batch_input();
    state.set_kv_cache_tokens_num(13);
    // The rollback boundary moved, but the forward still owns the old ID.
    EXPECT_FALSE(manager.allocate_sequence(&sequence, 20));
    EXPECT_EQ(mapped_window, original);
    EXPECT_EQ(state.blocks(BlockType::SWA).front().id(), first);
  }

  // Mapping a fresh ID still fails. Retry with the expired, backed block.
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 20));
  const auto window = state.blocks(BlockType::SWA);
  ASSERT_EQ(window.size(), 5u);
  EXPECT_FALSE(window.front().is_valid());
  EXPECT_EQ(window.back().id(), first);
  EXPECT_EQ(mapped_window, original);
  manager.deallocate_for_sequence(&sequence);
  EXPECT_EQ(mapped_window, (std::unordered_set<int32_t>{0}));
}

TEST(CompositeBlockManagerTest, SlidingWindowShortagePreservesSharedHistory) {
  auto options = window_only_options(/*num_blocks=*/4);
  options.enable_disagg_pd(true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager& leaf = *manager.leaf_of(BlockType::SWA);
  Sequence sequence =
      MakeTestSequence(/*index=*/0, std::vector<int32_t>(17, 7));
  Sequence sharing = MakeTestSequence(/*index=*/1, std::vector<int32_t>(17, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/12));
  const KVCacheState& state = sequence.kv_state();
  ASSERT_EQ(state.num_blocks(BlockType::SWA), 3u);
  const int32_t shared_id = state.blocks(BlockType::SWA)[0].id();
  sharing.add_blocks(BlockType::SWA, {state.blocks(BlockType::SWA)[0]});
  sequence.kv_state().set_kv_cache_tokens_num(/*num=*/12);

  EXPECT_FALSE(manager.allocate_sequence(&sequence, /*num_tokens=*/16));
  ASSERT_EQ(state.num_blocks(BlockType::SWA), 3u);
  ASSERT_TRUE(state.blocks(BlockType::SWA)[0].is_valid());
  EXPECT_EQ(state.blocks(BlockType::SWA)[0].id(), shared_id);
  EXPECT_EQ(state.blocks(BlockType::SWA)[0].ref_count(), 2u);
  EXPECT_EQ(leaf.num_free_blocks(), 0u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 12u);

  sharing.reset();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/16));
  const Slice<Block> blocks = state.blocks(BlockType::SWA);
  ASSERT_EQ(blocks.size(), 4u);
  EXPECT_FALSE(blocks[0].is_valid());
  ASSERT_TRUE(blocks[3].is_valid());
  EXPECT_EQ(blocks[3].id(), shared_id);
  EXPECT_EQ(blocks[3].manager(), &leaf);
  EXPECT_EQ(blocks[3].ref_count(), 1u);
  EXPECT_EQ(leaf.num_used_blocks(), 3u);
  manager.deallocate_for_sequence(&sequence);
  EXPECT_EQ(leaf.num_free_blocks(), 3u);
}

TEST(CompositeBlockManagerTest, LaterShortagePreservesRecyclableWindowSlots) {
  for (const bool enable_prefix_cache : {false, true}) {
    BlockManager::Options swa_options;
    swa_options.num_blocks(4)
        .block_size(4)
        .block_type(BlockType::SWA)
        .sliding_window_size(8)
        .swa_blocks_per_seq(2)
        .enable_prefix_cache(enable_prefix_cache);
    BlockManager::Options later_options;
    later_options.num_blocks(3)
        .block_size(12)
        .block_type(BlockType::C128)
        .enable_prefix_cache(enable_prefix_cache);
    BlockManager::Options c4_options = later_options;
    c4_options.num_blocks(/*value=*/8)
        .block_size(/*value=*/4)
        .block_type(
            /*value=*/BlockType::C4);
    CompositeBlockManager::PartitionMap leaves;
    leaves.emplace(
        legacy_cache_partition_id(swa_options.block_type()),
        CompositeBlockManager::LeafEntry{
            .leaf = std::make_unique<SlidingWindowBlockManager>(swa_options),
            .legacy_type = BlockType::SWA});
    for (const auto& options : {c4_options, later_options}) {
      leaves.emplace(legacy_cache_partition_id(options.block_type()),
                     CompositeBlockManager::LeafEntry{
                         .leaf = std::make_unique<BlockManagerImpl>(options),
                         .legacy_type = options.block_type()});
    }
    CompositeBlockManager manager(std::move(leaves), swa_options);
    Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(17, 7));
    ASSERT_TRUE(manager.allocate_sequence(
        &sequence, /*num_tokens=*/12, /*cache_prefix=*/false));
    sequence.kv_state().set_kv_cache_tokens_num(12);
    const int32_t recycled_id =
        sequence.kv_state().blocks(BlockType::SWA)[0].id();
    BlockManager* swa = manager.leaf_of(BlockType::SWA);
    if (enable_prefix_cache) {
      auto* blocks = sequence.kv_state().mutable_blocks(BlockType::SWA);
      swa->cache(sequence.tokens().slice(0, 12), *blocks);
    }
    std::vector<Block> held = manager.leaf_of(BlockType::C128)->allocate(1);
    ASSERT_EQ(held.size(), 1u);
    EXPECT_FALSE(manager.allocate_sequence(
        &sequence, /*num_tokens=*/16, /*cache_prefix=*/false));
    const Slice<Block> unchanged = sequence.kv_state().blocks(BlockType::SWA);
    ASSERT_EQ(unchanged.size(), 3u);
    EXPECT_TRUE(unchanged[0].is_valid());
    EXPECT_EQ(unchanged[0].id(), recycled_id);
    EXPECT_EQ(unchanged[0].ref_count(), 1u);
    EXPECT_EQ(swa->num_free_blocks(), 0u);
    EXPECT_EQ(swa->num_used_blocks(), 3u);
    EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 12u);

    held.clear();
    ASSERT_TRUE(manager.allocate_sequence(
        &sequence, /*num_tokens=*/16, /*cache_prefix=*/false));
    const Slice<Block> grown = sequence.kv_state().blocks(BlockType::SWA);
    ASSERT_EQ(grown.size(), 4u);
    EXPECT_FALSE(grown[0].is_valid());
    EXPECT_EQ(grown[3].id(), recycled_id);
    EXPECT_EQ(swa->num_used_blocks(), 3u);
    manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
    EXPECT_EQ(swa->num_used_blocks(), 0u);
  }
}

TEST(CompositeBlockManagerTest, SlidingWindowRestoreAllocatesSparseHistory) {
  const auto options = window_only_options(/*num_blocks=*/5);
  CompositeBlockManager manager(build_composite_partitions(options),
                                options,
                                CompositeBlockManager::CacheTier::HOST);
  Sequence sequence =
      MakeTestSequence(/*index=*/0, std::vector<int32_t>(21, 7));
  sequence.kv_state().set_kv_cache_tokens_num(/*num=*/14);
  KVCacheState& host = sequence.host_kv_state();
  const auto plan = manager.cache_growth_requirements(
      sequence, /*num_tokens=*/18, /*dp_rank=*/0);
  ASSERT_EQ(plan.partitions.size(), 1u);
  EXPECT_EQ(plan.partitions.front().growth.additional_blocks, 4u);
  EXPECT_EQ(host.num_blocks(BlockType::SWA), 0u);

  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/18));
  const Slice<Block> restored = host.blocks(BlockType::SWA);
  ASSERT_EQ(restored.size(), 5u);
  EXPECT_FALSE(restored[0].is_valid());
  for (size_t i = 1; i < restored.size(); ++i) {
    EXPECT_TRUE(restored[i].is_valid());
  }
  EXPECT_EQ(manager.leaf_of(BlockType::SWA)->num_used_blocks(), 4u);
  const int32_t tail_id = restored.back().id();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/20));
  ASSERT_EQ(host.num_blocks(BlockType::SWA), 5u);
  EXPECT_EQ(host.blocks(BlockType::SWA).back().id(), tail_id);
  EXPECT_EQ(host.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 14u);
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  host.reset();
}

// The post-grow hook advances KVCacheState::num_cached_blocks incrementally.
// Newly allocated blocks are present by then, but the token cursor limits the
// published range to blocks completed by the preceding forward.
TEST(CompositeBlockManagerTest, Dsv4PrefixCachePostGrowCursorAdvances) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 4 * kBlockSizeRatio128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  // Two-chunk prompt (2*C128). Chunk 1 is a single C128 block wide.
  const size_t chunk = kBlockSizeRatio128;
  const size_t total = 2 * chunk;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(total, 7));

  // Chunk 1: allocate + forward.
  ASSERT_TRUE(manager.allocate_sequence(&seq, chunk));
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA), 0u)
      << "post-grow hook has nothing to cache on the first allocate: kv=0";
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C4), 0u);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C128), 0u);
  seq.kv_state().incr_kv_cache_tokens_num(chunk);

  // Chunk 2 allocation triggers the post-grow hook, which now sees kv=chunk
  // worth of forwarded tokens and inserts them.
  ASSERT_TRUE(manager.allocate_sequence(&seq, total));
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA),
            chunk / kBaseBlockSize);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C4),
            chunk / kBlockSizeRatio4);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C128),
            chunk / kBlockSizeRatio128);
  EXPECT_EQ(manager.leaf_of(BlockType::SWA)->num_blocks_in_prefix_cache(), 4u);
  EXPECT_EQ(manager.leaf_of(BlockType::C4)->num_blocks_in_prefix_cache(), 32u);
  EXPECT_EQ(manager.leaf_of(BlockType::C128)->num_blocks_in_prefix_cache(), 1u);

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, Dsv4PrefixCacheSkipsPartialCacheUnitTail) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 2 * kBlockSizeRatio128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t completed_tokens = kBlockSizeRatio128 + kBlockSizeRatio4;
  Sequence seq =
      MakeTestSequence(0, std::vector<int32_t>(completed_tokens, 17));
  ASSERT_TRUE(manager.allocate_sequence(&seq, completed_tokens));
  seq.kv_state().incr_kv_cache_tokens_num(completed_tokens);
  manager.publish_prefix(&seq);

  EXPECT_EQ(manager.leaf_of(BlockType::SWA)->num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(manager.leaf_of(BlockType::C4)->num_blocks_in_prefix_cache(), 32u);
  EXPECT_EQ(manager.leaf_of(BlockType::C128)->num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA),
            kBlockSizeRatio128 / kBaseBlockSize);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C4),
            kBlockSizeRatio128 / kBlockSizeRatio4);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C128), 1u);

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, PublishedHistoryWaitsForExactRecurrentState) {
  BlockManager::Options options;
  options.num_blocks(32)
      .block_size(2)
      .enable_prefix_cache(true)
      .enable_linear_state(true)
      .linear_state_num_slots(8)
      .linear_state_chunk_stride(4);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens(11, 7);
  Sequence source = MakeTestSequence(0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&source, 4));
  source.kv_state().set_kv_cache_tokens_num(4);
  ASSERT_TRUE(manager.allocate_sequence(&source, 8));
  source.kv_state().set_kv_cache_tokens_num(8);
  manager.publish_prefix(&source);

  // History reached eight tokens. The live state becomes a checkpoint only
  // when growth preserves it before the following forward.
  const auto& dependencies = manager.prefix_dependencies();
  EXPECT_EQ(dependencies.published_units(source.kv_state()), 4u);
  Sequence early = MakeTestSequence(1, tokens);
  auto probes = manager.probe_prefix_cache(early);
  const auto blocks_for = [&](size_t slot) {
    return Slice<Block>(probes[slot].blocks);
  };
  EXPECT_TRUE(dependencies.has_checkpoint(4, blocks_for));
  EXPECT_FALSE(dependencies.has_checkpoint(6, blocks_for));
  EXPECT_FALSE(dependencies.has_checkpoint(8, blocks_for));
  manager.release_probes(probes);
  manager.allocate_shared_for_sequence(&early);
  EXPECT_EQ(early.kv_cache_tokens_num(), 4u);

  ASSERT_TRUE(manager.allocate_sequence(&source, 10));
  Sequence late = MakeTestSequence(2, tokens);
  probes = manager.probe_prefix_cache(late);
  EXPECT_TRUE(dependencies.has_checkpoint(8, blocks_for));
  manager.release_probes(probes);
  manager.allocate_shared_for_sequence(&late);
  EXPECT_EQ(late.kv_cache_tokens_num(), 8u);
}

TEST(CompositeBlockManagerTest,
     RecurrentCheckpointRetainsItsForwardDependency) {
  BlockManager::Options options;
  options.num_blocks(32)
      .block_size(4)
      .enable_prefix_cache(true)
      .enable_linear_state(true)
      .linear_state_num_slots(8)
      .linear_state_chunk_stride(4);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence source = MakeTestSequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_TRUE(manager.allocate_sequence(&source, 4));
  auto producer = manager.begin_prefix_batch();
  source.kv_state().set_prefix_producer(producer->prefix_producer());
  source.kv_state().set_kv_cache_tokens_num(4);
  producer->submit_forward();
  auto next = manager.begin_prefix_batch();
  ASSERT_TRUE(manager.allocate_sequence(&source, 8));
  Sequence ordered = MakeTestSequence(1, {1, 2, 3, 4, 5, 6, 7, 8, 10});
  ordered.kv_state().set_prefix_consumer(next->prefix_producer());
  manager.allocate_shared_for_sequence(&ordered);
  EXPECT_EQ(ordered.kv_cache_tokens_num(), 4u);
  const int32_t checkpoint = ordered.get_linear_state_slot_id();
  Sequence independent = MakeTestSequence(2, {1, 2, 3, 4, 5, 6, 7, 8, 11});
  manager.allocate_shared_for_sequence(&independent);
  EXPECT_EQ(independent.kv_cache_tokens_num(), 0u);
  producer->complete_forward();
  Sequence completed = MakeTestSequence(3, {1, 2, 3, 4, 5, 6, 7, 8, 12});
  manager.allocate_shared_for_sequence(&completed);
  EXPECT_EQ(completed.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(completed.get_linear_state_slot_id(), checkpoint);
}

TEST(CompositeBlockManagerTest,
     Dsv4RestorePublicationBoundsEveryLeafByCompletedCopy) {
  for (const size_t restored_tokens : {0u,
                                       kBlockSizeRatio128 - 1,
                                       kBlockSizeRatio128,
                                       kBlockSizeRatio128 + kBlockSizeRatio4}) {
    SCOPED_TRACE(restored_tokens);
    BlockManager::Options opts = MakeCompositeOptions(
        /*base_num_blocks=*/4096,
        kBaseBlockSize,
        /*window_size=*/4 * kBaseBlockSize,
        /*max_seqs_per_batch=*/4);
    set_swa_capacity_for_token_budget(&opts, 2 * kBlockSizeRatio128);
    CompositeBlockManager manager(build_composite_partitions(opts), opts);
    const size_t advanced_tokens = 2 * kBlockSizeRatio128;
    Sequence seq =
        MakeTestSequence(0, std::vector<int32_t>(advanced_tokens + 1, 19));
    ASSERT_TRUE(manager.allocate_sequence(&seq, advanced_tokens));

    // Overlapped input construction may advance the cursor past the H2D copy.
    seq.kv_state().set_kv_cache_tokens_num(advanced_tokens);
    manager.publish_prefix(&seq, advanced_tokens);
    EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C128), 0u);
    manager.publish_prefix_up_to(&seq, restored_tokens);
    const size_t expected_tokens =
        restored_tokens / kBlockSizeRatio128 * kBlockSizeRatio128;
    EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA),
              expected_tokens / kBaseBlockSize);
    EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C4),
              expected_tokens / kBlockSizeRatio4);
    EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::C128),
              expected_tokens / kBlockSizeRatio128);

    Sequence replay =
        MakeTestSequence(1, std::vector<int32_t>(advanced_tokens + 1, 19));
    manager.allocate_shared_for_sequence(&replay);
    EXPECT_EQ(replay.kv_cache_tokens_num(), expected_tokens);
    manager.deallocate_for_sequence(&replay);
    manager.deallocate_for_sequence(&seq);
  }
}

// v2b: exact-repeat safe-hit hits the pop path -- when a fresh sequence has a
// prompt whose entire length is cached, safe_hit_tokens is popped by one
// c128 block worth of tokens so the forward has data to process. The test
// verifies kv_cache_tokens_num after mount is strictly less than the prompt.
TEST(CompositeBlockManagerTest, Dsv4PrefixCacheExactRepeatPopsOneC128) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 4 * kBlockSizeRatio128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t num_tokens = 3 * kBlockSizeRatio128;
  const std::vector<int32_t> prompt(num_tokens, 42);
  Sequence seq_first = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq_first, num_tokens));
  seq_first.kv_state().incr_kv_cache_tokens_num(num_tokens);
  manager.deallocate_for_sequence(&seq_first);
  seq_first.reset();

  Sequence seq_hit = MakeTestSequence(1, prompt);
  manager.allocate_shared_for_sequence(&seq_hit);
  // Full-length hit → pop one c128 block. Expect kv = num_tokens - c128.
  EXPECT_EQ(seq_hit.kv_state().kv_cache_tokens_num(),
            num_tokens - kBlockSizeRatio128);

  manager.deallocate_for_sequence(&seq_hit);
}

TEST(CompositeBlockManagerTest,
     Dsv4ExactRepeatRejectsEvictedPreviousSwaWindow) {
  const uint32_t window_size = 4 * kBaseBlockSize;
  BlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  set_swa_capacity_for_token_budget(&opts, 2 * kBlockSizeRatio128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t prompt_tokens = 2 * kBlockSizeRatio128;
  const std::vector<int32_t> prompt_a(prompt_tokens, 42);
  Sequence source = MakeTestSequence(/*index=*/0, prompt_a);
  ASSERT_TRUE(manager.allocate_sequence(&source, prompt_tokens));
  source.kv_state().incr_kv_cache_tokens_num(prompt_tokens);
  manager.deallocate_for_sequence(&source);
  source.reset();

  // Evict the older SWA window while retaining the C4/C128 prefix.
  const std::vector<int32_t> prompt_b(prompt_tokens, 43);
  Sequence pressure = MakeTestSequence(/*index=*/1, prompt_b);
  ASSERT_TRUE(manager.allocate_sequence(&pressure, prompt_tokens));

  Sequence probe = MakeTestSequence(/*index=*/2, prompt_a);
  manager.allocate_shared_for_sequence(&probe);
  EXPECT_EQ(probe.kv_state().kv_cache_tokens_num(), 0u);

  manager.deallocate_for_sequence(&probe);
  manager.deallocate_for_sequence(&pressure);
}

TEST(CompositeBlockManagerTest,
     GroupedRestoreRequiresDenseCoverageAndACompleteSparseWindow) {
  BlockManager::Options options = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      /*window_size=*/3 * kBaseBlockSize,
      /*max_seqs_per_batch=*/1);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens(3 * kBlockSizeRatio128 + 1, 47);

  // C4 stops inside the third restore unit, while C128 covers all three.
  for (const BlockType type : {BlockType::C4, BlockType::C128}) {
    BlockManager* leaf = manager.leaf_of(type);
    const size_t count = type == BlockType::C4 ? 65 : 3;
    std::vector<Block> blocks = leaf->allocate(count);
    ASSERT_EQ(blocks.size(), count);
    leaf->cache(tokens, blocks);
    leaf->deallocate(blocks);
  }

  BlockManager* swa = manager.leaf_of(BlockType::SWA);
  std::vector<Block> sparse(3 * kBlockSizeRatio128 / kBaseBlockSize);
  std::vector<Block> allocated = swa->allocate(/*num_blocks=*/8);
  ASSERT_EQ(allocated.size(), 8u);
  // The first and third windows are complete; the second has an interior hole.
  const std::array<size_t, 8> positions = {
      125, 126, 127, 253, 255, 381, 382, 383};
  for (size_t index = 0; index < positions.size(); ++index) {
    sparse[positions[index]] = std::move(allocated[index]);
  }
  swa->cache(tokens, sparse);
  swa->deallocate(sparse);

  Sequence sequence = MakeTestSequence(/*index=*/0, tokens);
  manager.allocate_shared_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), kBlockSizeRatio128);
  EXPECT_EQ(sequence.kv_state().shared_blocks_num(BlockType::C4), 32u);
  EXPECT_EQ(sequence.kv_state().shared_blocks_num(BlockType::C128), 1u);
  const Slice<Block> restored = sequence.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(restored.size(), 128u);
  EXPECT_FALSE(restored.front().is_valid());
  EXPECT_TRUE(restored[125].is_valid());
  EXPECT_TRUE(restored[126].is_valid());
  EXPECT_TRUE(restored[127].is_valid());
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeBlockManagerTest, WindowOnlyDraftKeepsRequestLocalPages) {
  auto opts = MakeCompositeOptions(128, kBaseBlockSize, 128, 4);
  opts.grouped_partitions(
          test::grouped_cache_partitions(kBaseBlockSize, 128, {}))
      .enable_prefix_cache(true);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const std::vector<int32_t> prompt(257, 7);
  Sequence first = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&first, prompt.size()));
  first.kv_state().set_kv_cache_tokens_num(prompt.size());
  manager.publish_prefix(&first);

  Sequence second = MakeTestSequence(1, prompt);
  manager.allocate_shared_for_sequence(&second);
  EXPECT_EQ(second.kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(manager.allocate_sequence(&second, prompt.size()));
  const auto first_window = first.kv_state().blocks(BlockType::SWA);
  const auto second_window = second.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(first_window.size(), 3u);
  ASSERT_EQ(second_window.size(), 3u);
  EXPECT_NE(first_window[2].id(), second_window[2].id());
}

TEST(CompositeBlockManagerTest,
     CompletedPrefillPublishesDeferredEncoderWindow) {
  const auto options = bounded_replay_options(/*window_size=*/128);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> prompt(769, 7);
  Sequence producer = MakeTestSequence(/*index=*/0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&producer, /*num_tokens=*/512));
  producer.kv_state().set_kv_cache_tokens_num(512);
  manager.publish_prefix(&producer);

  Sequence early = MakeTestSequence(/*index=*/1, prompt);
  manager.allocate_shared_for_sequence(&early);
  ASSERT_EQ(early.kv_state().shared_tokens_num(), 512u);
  EXPECT_EQ(early.kv_state().swa_replay_start(), std::optional<size_t>(384));
  EXPECT_TRUE(early.kv_state().blocks(BlockType::SWA).empty());

  // Finishing prefill must also publish the window at the already shared
  // history boundary. The decoder suffix still limits both readers to 512.
  ASSERT_TRUE(manager.allocate_sequence(&producer, prompt.size()));
  producer.kv_state().set_kv_cache_tokens_num(prompt.size());
  manager.publish_prefix(&producer);

  Sequence late = MakeTestSequence(/*index=*/2, prompt);
  manager.allocate_shared_for_sequence(&late);
  EXPECT_EQ(late.kv_cache_tokens_num(), 512u);
  EXPECT_FALSE(late.kv_state().swa_replay_start().has_value());
  const auto window = late.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(window.size(), 4u);
  ASSERT_TRUE(window.back().is_valid());
  EXPECT_EQ(window.back().id(),
            producer.kv_state().blocks(BlockType::SWA)[3].id());
}

TEST(CompositeBlockManagerTest, RestoredPrefixKeepsDecoderWindowRequestLocal) {
  const auto opts = bounded_replay_options(/*window_size=*/128);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  std::vector<int32_t> prompt(769, 7);
  Sequence a = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&a, prompt.size()));
  a.kv_state().set_kv_cache_tokens_num(prompt.size());
  manager.publish_prefix(&a);

  prompt.back() = 8;
  Sequence b = MakeTestSequence(1, prompt);
  manager.allocate_shared_for_sequence(&b);
  ASSERT_EQ(b.kv_cache_tokens_num(), 512u);
  ASSERT_FALSE(b.kv_state().swa_replay_start().has_value());

  // At the exact restore boundary the decoder needs only logical placeholders.
  ASSERT_TRUE(manager.allocate_sequence(&b, /*num_tokens=*/512));
  const auto restored = b.kv_state().secondary_window_blocks();
  ASSERT_EQ(restored.size(), 4u);
  for (const Block& block : restored) {
    EXPECT_FALSE(block.is_valid());
  }

  ASSERT_TRUE(manager.allocate_sequence(&b, 640));
  const auto a_encoder = a.kv_state().blocks(BlockType::SWA);
  const auto b_encoder = b.kv_state().blocks(BlockType::SWA);
  ASSERT_GT(a_encoder.size(), 3u);
  ASSERT_GT(b_encoder.size(), 3u);
  ASSERT_TRUE(b_encoder[3].is_valid());
  EXPECT_EQ(b_encoder[3].id(), a_encoder[3].id());

  // The private table skips restored history and starts allocating at token
  // 512.
  const auto decoder = b.kv_state().secondary_window_blocks();
  ASSERT_EQ(decoder.size(), 5u);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_FALSE(decoder[i].is_valid());
  }
  ASSERT_TRUE(decoder[4].is_valid());
  const int32_t b_page = decoder[4].id();
  for (const Block& block : a.kv_state().secondary_window_blocks()) {
    EXPECT_NE(block.id(), b_page);
  }
  const BlockManager* decoder_pool = decoder[4].manager();
  const auto& tables = b.kv_state().cache_tables();
  ASSERT_NE(tables, nullptr);
  ASSERT_NE(tables->decoder_window(), nullptr);
  EXPECT_EQ(decoder_pool->partition_id(),
            tables->decoder_window()->partition_id);
  const size_t free_before = decoder_pool->num_free_blocks();
  const size_t a_pages =
      a.kv_state().view(decoder_pool->partition_id()).resident_blocks;
  ASSERT_GT(a_pages, 0u);
  manager.deallocate_for_sequence(&a);
  EXPECT_EQ(decoder_pool->num_free_blocks(), free_before + a_pages);
  b.kv_state().set_kv_cache_tokens_num(640);
  ASSERT_TRUE(manager.allocate_sequence(&b, prompt.size()));
  EXPECT_EQ(b.kv_state().blocks(decoder_pool->partition_id())[4].id(), b_page);
}

// DSV4 D-side (instance_is_decode=true) should skip the SWA leaf's prefix
// cache entirely: no shared blocks on SWA even when the same prompt was
// previously seeded. C4 / C128 continue to hit because the role predicate
// only masks SWA / LINEAR / EMBEDDING on the DECODE side. This is the mirror of
// Dsv4PrefixCacheHitOnRepeatedPrefix under the DECODE role.
TEST(CompositeBlockManagerTest, DecodeRoleSkipsSwaPrefixCache) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  BlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 3 * kBlockSizeRatio128);
  // First seed the cache under a PREFILL role so all three leaves publish
  // their blocks -- then swap in a DECODE-role composite that shares the
  // hash space via the same leaf construction path.
  ASSERT_TRUE(opts.enable_prefix_cache());
  {
    CompositeBlockManager prefill_manager(build_composite_partitions(opts),
                                          opts);
    const size_t num_tokens = 2 * kBlockSizeRatio128;
    const std::vector<int32_t> prompt(num_tokens, 7);
    Sequence seq_seed = MakeTestSequence(0, prompt);
    ASSERT_TRUE(prefill_manager.allocate_sequence(&seq_seed, num_tokens));
    seq_seed.kv_state().incr_kv_cache_tokens_num(num_tokens);
    prefill_manager.deallocate_for_sequence(&seq_seed);
    seq_seed.reset();

    // Under the PREFILL role, SWA/C4/C128 all hit.
    Sequence seq_p_hit = MakeTestSequence(1, prompt);
    prefill_manager.allocate_shared_for_sequence(&seq_p_hit);
    EXPECT_GT(seq_p_hit.kv_state().shared_blocks_num(BlockType::SWA), 0u);
    EXPECT_GT(seq_p_hit.kv_state().shared_blocks_num(BlockType::C4), 0u);
    EXPECT_GT(seq_p_hit.kv_state().shared_blocks_num(BlockType::C128), 0u);
    prefill_manager.deallocate_for_sequence(&seq_p_hit);
  }

  // A fresh decode manager probes only its two compressed histories.
  BlockManager::Options decode_opts = opts;
  decode_opts.instance_is_decode(true);
  CompositeBlockManager decode_manager(build_composite_partitions(decode_opts),
                                       decode_opts);
  const size_t num_tokens = 2 * kBlockSizeRatio128;
  const std::vector<int32_t> prompt(num_tokens, 7);
  Sequence seq_d = MakeTestSequence(2, prompt);
  decode_manager.allocate_shared_for_sequence(&seq_d);
  // SWA prefix cache is off on DECODE ⇒ never hits.
  EXPECT_EQ(seq_d.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  // C4/C128 caches are fresh (per-manager) so also zero here, but the intent
  // is: the participate predicate keeps them enabled so future hits work.
  EXPECT_EQ(seq_d.kv_state().shared_blocks_num(BlockType::C4), 0u);
  EXPECT_EQ(seq_d.kv_state().shared_blocks_num(BlockType::C128), 0u);
  // No safe_hit_tokens change either (nothing mounted).
  EXPECT_EQ(seq_d.kv_state().kv_cache_tokens_num(), 0u);

  decode_manager.deallocate_for_sequence(&seq_d);
}

TEST(CompositeBlockManagerTest, DecodeInitialSwaAllocationKeepsOnlyWindowTail) {
  const uint32_t window_size = 2 * kBaseBlockSize;
  BlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true).enable_prefix_cache(false).swa_num_blocks(
      /*two windows plus padding=*/5);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t logical_blocks = 10;
  const size_t num_tokens = logical_blocks * kBaseBlockSize;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(num_tokens, 7));

  ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
  const std::vector<Block> swa = SwaBlocks(seq);
  ASSERT_EQ(swa.size(), logical_blocks);
  for (size_t i = 0; i < logical_blocks - 2; ++i) {
    EXPECT_FALSE(swa[i].is_valid());
  }
  EXPECT_TRUE(swa[logical_blocks - 2].is_valid());
  EXPECT_TRUE(swa[logical_blocks - 1].is_valid());

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     DecodeInitialSwaAllocationCoversNonAlignedWindow) {
  const uint32_t window_size = kBaseBlockSize;
  BlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true)
      .enable_prefix_cache(false)
      .num_speculative_tokens(5)
      .swa_num_blocks(/*two windows plus padding=*/5);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t num_tokens = 10000;
  const size_t logical_blocks =
      (num_tokens + kBaseBlockSize - 1) / kBaseBlockSize;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(num_tokens, 7));

  ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
  const std::vector<Block> swa = SwaBlocks(seq);
  ASSERT_EQ(swa.size(), logical_blocks);
  for (size_t i = 0; i < logical_blocks - 2; ++i) {
    EXPECT_FALSE(swa[i].is_valid());
  }
  EXPECT_TRUE(swa[logical_blocks - 2].is_valid());
  EXPECT_TRUE(swa[logical_blocks - 1].is_valid());

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     DecodeInitialSwaAllocationKeepsBlockContainingWindowStart) {
  const uint32_t window_size = kBaseBlockSize;
  BlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true)
      .enable_prefix_cache(false)
      .num_speculative_tokens(0)
      .swa_num_blocks(/*two windows plus padding=*/5);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const size_t num_tokens = 2 * kBaseBlockSize - 1;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(num_tokens, 7));

  ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
  const std::vector<Block> swa = SwaBlocks(seq);
  ASSERT_EQ(swa.size(), 2u);
  EXPECT_TRUE(swa[0].is_valid());
  EXPECT_TRUE(swa[1].is_valid());

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     DecodeLinearWithoutPrefixCacheKeepsReceivedState) {
  const uint32_t block_size = 128;
  const uint32_t num_blocks = 128;
  BlockManager::Options opts;
  opts.num_blocks(num_blocks)
      .block_size(block_size)
      .enable_linear_state(true)
      .linear_state_chunk_stride(128)
      .linear_state_num_slots(64)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  EXPECT_FALSE(manager.leaf_of(BlockType::KV)->options().enable_prefix_cache());
  EXPECT_FALSE(
      manager.leaf_of(BlockType::LINEAR)->options().enable_prefix_cache());

  const std::vector<int32_t> prompt(4 * block_size, 5);
  Sequence seq = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq, prompt.size()));
  const int32_t received_id = seq.get_linear_state_slot_id();
  ASSERT_TRUE(manager.allocate_sequence(&seq, prompt.size()));
  EXPECT_EQ(seq.get_linear_state_slot_id(), received_id);
  seq.kv_state().incr_kv_cache_tokens_num(prompt.size());

  EXPECT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
  seq.append_token(Token(/*id=*/8));
  ASSERT_TRUE(manager.allocate_sequence(&seq, seq.num_tokens()));
  ASSERT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(seq.get_linear_state_slot_id(), received_id);
  seq.kv_state().incr_kv_cache_tokens_num(1);
  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     LinearLeavesRetainIndependentCheckpointIntervals) {
  for (const int32_t chunk_tokens : {4, 8}) {
    BlockManager::Options options;
    options.num_blocks(64)
        .block_size(2)
        .enable_linear_state(true)
        .linear_state_num_slots(16)
        .linear_state_chunk_stride(chunk_tokens)
        .enable_prefix_cache(true);
    CompositeBlockManager manager(build_composite_partitions(options), options);
    EXPECT_EQ(manager.leaf_of(/*type=*/BlockType::LINEAR)->block_size(),
              chunk_tokens);
  }
}

TEST(CompositeBlockManagerTest,
     LinearPrefixCacheRejectsUnresolvedCheckpointInterval) {
  BlockManager::Options options;
  options.num_blocks(64)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_num_slots(16)
      .enable_prefix_cache(true);
  EXPECT_DEATH(build_composite_partitions(options), "must be positive");
}

TEST(CompositeBlockManagerTest, DecodeRoleLinearDefaultStrideDoesNotAbort) {
  const uint32_t block_size = 128;
  const uint32_t num_blocks = 128;
  BlockManager::Options opts;
  opts.num_blocks(num_blocks)
      .block_size(block_size)
      .enable_linear_state(true)
      .linear_state_num_slots(64)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  // Construction must succeed (no FATAL) with the default stride on the decode
  // role, and a fresh sequence must still get a working LINEAR slot.
  CompositeBlockManager manager(build_composite_partitions(opts), opts);

  const std::vector<int32_t> prompt(4 * block_size, 5);
  Sequence seq = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq, prompt.size()));
  seq.kv_state().incr_kv_cache_tokens_num(prompt.size());
  EXPECT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryPoolUsesInjectedAllocatorForEveryDpRank) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/2);
  KVCacheManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(16)
      .model_id(kInjectedCacheModel);
  {
    KVCacheManager pool(options, /*dp_size=*/2, &allocator);
    pool.reserve_virtual_memory_padding_blocks();
    ASSERT_EQ(allocator.allocation_requests.size(), 2u);
    EXPECT_EQ(allocator.allocation_requests[0],
              std::make_pair(std::string(kInjectedCacheModel), int32_t{0}));
    EXPECT_EQ(allocator.allocation_requests[1],
              std::make_pair(std::string(kInjectedCacheModel), int32_t{1}));
    EXPECT_EQ(allocator.prealloc_starts, 1);

    Sequence sequence = MakeTestSequence(
        /*index=*/0, std::vector<int32_t>(/*count=*/8, /*value=*/1));
    ASSERT_TRUE(pool.allocate(&sequence));
    const Slice<Block> blocks =
        sequence.kv_state().blocks(/*type=*/BlockType::KV);
    ASSERT_EQ(blocks.size(), 2u);
    EXPECT_NE(blocks.front().id(), 0);
    EXPECT_NE(blocks.back().id(), 0);
    pool.deallocate_without_cache(&sequence);
  }
  ASSERT_EQ(allocator.released_pages.size(), 2u);
  const std::set<std::pair<std::string, int32_t>> released_pages(
      allocator.released_pages.begin(), allocator.released_pages.end());
  const std::set<std::pair<std::string, int32_t>> expected_released_pages = {
      {kInjectedCacheModel, 0}, {kInjectedCacheModel, 1}};
  EXPECT_EQ(released_pages, expected_released_pages);
}

TEST(CompositeBlockManagerTest, HistoryPlanningDoesNotEvictCachedBlocks) {
  BlockManager::Options options;
  options.num_blocks(5).block_size(4).enable_prefix_cache(true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager& leaf = *manager.leaf_of(BlockType::KV);
  const std::vector<int32_t> tokens = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<Block> cached = leaf.allocate(/*num_blocks=*/4);
  ASSERT_EQ(cached.size(), 4u);
  leaf.cache(tokens, cached);
  leaf.release(cached);
  ASSERT_EQ(leaf.num_blocks_in_prefix_cache(), 4u);
  ASSERT_EQ(leaf.num_free_blocks(), 0u);
  Sequence sequence = MakeTestSequence(/*index=*/0, {21, 22, 23, 24, 25});
  const auto plan = manager.cache_growth_requirements(
      sequence, /*num_tokens=*/8, /*dp_rank=*/0);
  ASSERT_EQ(plan.partitions.size(), 1u);
  EXPECT_EQ(plan.partitions.front().growth.additional_blocks, 2u);
  EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 4u);
  EXPECT_EQ(leaf.num_free_blocks(), 0u);
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());

  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/8));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_LT(leaf.num_blocks_in_prefix_cache(), 4u);
  const auto held = manager.cache_growth_requirements(
      sequence, /*num_tokens=*/8, /*dp_rank=*/0);
  EXPECT_EQ(held.partitions.front().growth.additional_blocks, 0u);
  manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
}

TEST(CompositeBlockManagerTest, VirtualHistoryPlanningDoesNotMapPages) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_prefix_cache(false)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(kVmmBlockBytes)
      .model_id(kHistoryPlanModel);
  CompositeBlockManager manager(
      build_composite_partitions(options, /*dp_rank=*/0, &allocator), options);
  Sequence sequence = MakeTestSequence(/*index=*/0, {1});
  const auto too_large = manager.cache_growth_requirements(
      sequence, /*num_tokens=*/20, /*dp_rank=*/0);
  ASSERT_EQ(too_large.partitions.size(), 1u);
  EXPECT_EQ(too_large.partitions.front().growth.additional_blocks, 5u);
  EXPECT_TRUE(allocator.allocation_requests.empty());
  EXPECT_TRUE(allocator.released_pages.empty());
  EXPECT_FALSE(manager.allocate_sequence(&sequence, /*num_tokens=*/20));
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kHistoryPlanModel, /*dp_rank=*/0), 0u);

  const size_t allocation_attempts = allocator.allocation_requests.size();
  const auto fits = manager.cache_growth_requirements(
      sequence, /*num_tokens=*/12, /*dp_rank=*/0);
  EXPECT_EQ(fits.partitions.front().growth.additional_blocks, 3u);
  EXPECT_EQ(allocator.allocation_requests.size(), allocation_attempts);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/12));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 3u);
  const int32_t last_id = sequence.kv_state().blocks(BlockType::KV).back().id();
  const size_t mappings = allocator.allocation_requests.size();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/10));
  EXPECT_EQ(allocator.allocation_requests.size(), mappings);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV).back().id(), last_id);
  manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
}

TEST(CompositeBlockManagerTest, RecurrentShortageCancelsVirtualHistoryGrowth) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  allocator.last_backed_id = 11;
  BlockManager::Options options;
  options.num_blocks(12)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .model_id(kInjectedCacheModel)
      .enable_prefix_cache(false)
      .enable_linear_state(true)
      .linear_state_num_slots(2)
      .enable_disagg_pd(true);
  CompositeBlockManager manager(
      build_composite_partitions(options, /*dp_rank=*/0, &allocator), options);
  manager.reserve_virtual_memory_padding_blocks();
  Sequence active = MakeTestSequence(0, {1, 2, 3, 4});
  ASSERT_TRUE(manager.allocate_sequence(&active, 4));
  const int32_t live_id = active.kv_state().blocks(BlockType::KV).front().id();

  // The only writable slot is busy. History must not be mapped on its own.
  const auto original = allocator.mapped;
  Sequence waiting = MakeTestSequence(1, std::vector<int32_t>(32, 2));
  EXPECT_FALSE(manager.allocate_sequence(&waiting, 32));
  EXPECT_FALSE(waiting.kv_state().has_any_blocks());
  EXPECT_EQ(allocator.mapped, original);
  EXPECT_EQ(active.kv_state().blocks(BlockType::KV).front().id(), live_id);

  manager.deallocate_for_sequence(&active, /*cache_prefix=*/false);
  ASSERT_TRUE(manager.allocate_sequence(&waiting, 32));
  const auto history = waiting.kv_state().blocks(BlockType::KV);
  ASSERT_EQ(history.size(), 8u);
  const auto* leaf = manager.leaf_of(BlockType::KV);
  for (const Block& block : history) {
    EXPECT_EQ(block.manager(), leaf);
  }
  EXPECT_EQ(waiting.kv_state().num_blocks(BlockType::LINEAR), 1u);
  waiting.kv_state().start_pd_receive(/*target_tokens=*/32);
  auto receive = waiting.kv_state().pd_transfer();
  manager.deallocate_for_sequence(&waiting, /*cache_prefix=*/false);
  ASSERT_EQ(allocator.mapped.size(), 1u);
  const auto& partitions = allocator.mapped.at(CacheNamespace::MAIN);
  EXPECT_EQ(partitions.at(0).size(), 9u);
  EXPECT_EQ(partitions.at(1).size(), 2u);
  EXPECT_FALSE(receive->prepare_pull({}));
  receive.reset();
  EXPECT_EQ(partitions.at(0), (std::unordered_set<int32_t>{0}));
  EXPECT_EQ(partitions.at(1), (std::unordered_set<int32_t>{0}));
}

TEST(CompositeBlockManagerTest, VirtualForwardPinsPrivateStateUntilCompletion) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  allocator.last_backed_id = 8;
  BlockManager::Options options;
  options.num_blocks(9)
      .block_size(2)
      .enable_vmm_kvcache(true)
      .model_id(kInjectedCacheModel)
      .enable_prefix_cache(true)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(2);
  CompositeBlockManager manager(
      build_composite_partitions(options, /*dp_rank=*/0, &allocator), options);
  manager.reserve_virtual_memory_padding_blocks();
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 2));
  const auto slot = sequence.get_linear_state_slot_id();
  BatchState batch;
  batch.add(&sequence, 2);
  batch.prepare_batch_input();
  batch.submit_forward();
  sequence.kv_state().set_kv_cache_tokens_num(2);
  // The in-flight reference is not a shared prefix. The sole writable
  // slot must still support the next chunk.
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 4));
  EXPECT_EQ(sequence.get_linear_state_slot_id(), slot);
  manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
  const auto& slots = allocator.mapped.at(CacheNamespace::MAIN).at(1);
  EXPECT_TRUE(slots.contains(slot));
  batch.complete_forward();
  EXPECT_EQ(slots, (std::unordered_set<int32_t>{0}));
}

TEST(CompositeBlockManagerTest, UncommittedVirtualPagesRemainPrivate) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1, /*max_pages_per_dp=*/2);
  BlockManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .virtual_block_bytes(kVmmBlockBytes)
      .model_id(kInjectedCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
  leaf.reserve_virtual_memory_padding_blocks();
  auto pending = leaf.reserve_history_blocks(4);
  ASSERT_TRUE(pending);
  EXPECT_EQ(pending->size(), 4u);
  EXPECT_TRUE(leaf.allocate(1).empty());
  pending.reset();
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
  EXPECT_EQ(allocator.get_num_inuse_virt_pages(kInjectedCacheModel, 0), 1u);

  auto retry = leaf.reserve_history_blocks(4);
  ASSERT_TRUE(retry);
  auto blocks = std::move(*retry).take_blocks();
  ASSERT_EQ(blocks.size(), 4u);
  auto neighbors = leaf.allocate(3);
  ASSERT_EQ(neighbors.size(), 3u);
  blocks.clear();
  EXPECT_EQ(allocator.get_num_inuse_virt_pages(kInjectedCacheModel, 0), 2u);
  neighbors.clear();
  EXPECT_EQ(allocator.get_num_inuse_virt_pages(kInjectedCacheModel, 0), 1u);
}

TEST(CompositeBlockManagerTest, PagedShortageRejectsGrowthBeforeMapping) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(16)
      .model_id(kInjectedCacheModel);
  auto leaves = build_composite_partitions(options, /*dp_rank=*/0, &allocator);
  BlockManager& leaf = *leaves.begin()->second.leaf;

  // One page holds four blocks. Reject both pages as a batch.
  EXPECT_TRUE(leaf.allocate(/*num_blocks=*/5).empty());
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kInjectedCacheModel, /*dp_rank=*/0),
      0u);
  EXPECT_TRUE(allocator.released_pages.empty());
  std::vector<Block> blocks = leaf.allocate(/*num_blocks=*/1);
  ASSERT_EQ(blocks.size(), 1u);
  blocks.clear();
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kInjectedCacheModel, /*dp_rank=*/0),
      0u);
  EXPECT_EQ(allocator.released_pages.size(), 1u);
}

TEST(CompositeBlockManagerTest, VirtualPrefixRetainsPagesAndReusesBlockIds) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(true);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kPrefixCacheModel);
  {
    VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
    const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<Block> blocks = leaf.allocate(/*num_blocks=*/2);
    ASSERT_EQ(blocks.size(), 2u);
    const std::vector<int32_t> block_ids = {blocks[0].id(), blocks[1].id()};
    leaf.cache(tokens, blocks);
    leaf.deallocate(blocks);
    blocks.clear();

    EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 2u);
    EXPECT_EQ(leaf.num_used_blocks(), 0u);
    EXPECT_EQ(leaf.num_free_blocks(), 3u);
    EXPECT_EQ(
        allocator.get_num_inuse_virt_pages(kPrefixCacheModel, /*dp_rank=*/0),
        1u);
    EXPECT_TRUE(allocator.released_pages.empty());

    std::vector<Block> matched = leaf.allocate_shared(tokens);
    ASSERT_EQ(matched.size(), 2u);
    EXPECT_EQ(matched[0].id(), block_ids[0]);
    EXPECT_EQ(matched[1].id(), block_ids[1]);
    EXPECT_EQ(leaf.num_used_blocks(), 2u);
    EXPECT_EQ(allocator.allocation_requests.size(), 1u);
    leaf.deallocate(matched);
    matched.clear();
    EXPECT_EQ(leaf.num_used_blocks(), 0u);
  }
  EXPECT_EQ(allocator.released_pages.size(), 1u);
}

TEST(CompositeBlockManagerTest, VirtualGrowthEvictsOnlyTheUnfundedTail) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1, /*max_pages_per_dp=*/2);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 2);
  auto manager = make_vmm_prefix_manager(allocator);
  manager->reserve_virtual_memory_padding_blocks();
  const std::vector<int32_t> tokens(12, 7);
  auto prefix = manager->allocate(3);
  ASSERT_EQ(prefix.size(), 3u);
  manager->cache(tokens, prefix);
  manager->release(prefix);

  // The unissued page supplies four blocks. Only one cached block must go.
  auto growth = manager->allocate(5);
  ASSERT_EQ(growth.size(), 5u);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(manager->allocate_shared(tokens).size(), 2u);
}

TEST(CompositeBlockManagerTest, VirtualPrefixEvictsIdleBlocksUnderPressure) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(true);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kPrefixCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
  const std::vector<int32_t> tokens(16, 7);
  std::vector<Block> cached = leaf.allocate(/*num_blocks=*/4);
  ASSERT_EQ(cached.size(), 4u);
  const std::vector<int32_t> prefix_ids = {cached[0].id(), cached[1].id()};
  leaf.cache(tokens, cached);
  leaf.deallocate(cached);
  cached.clear();
  ASSERT_EQ(leaf.num_blocks_in_prefix_cache(), 4u);
  EXPECT_EQ(leaf.num_used_blocks(), 0u);

  std::vector<Block> replacement = leaf.allocate(/*num_blocks=*/2);
  ASSERT_EQ(replacement.size(), 2u);
  EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(leaf.num_used_blocks(), 2u);
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kPrefixCacheModel, /*dp_rank=*/0), 1u);
  EXPECT_TRUE(allocator.released_pages.empty());
  std::vector<Block> matched = leaf.allocate_shared(tokens);
  ASSERT_EQ(matched.size(), 2u);
  EXPECT_EQ(matched[0].id(), prefix_ids[0]);
  EXPECT_EQ(matched[1].id(), prefix_ids[1]);
  leaf.deallocate(matched);
  matched.clear();
  leaf.deallocate(replacement);
  replacement.clear();
}

TEST(CompositeBlockManagerTest, VirtualPrefixCannotEvictBlocksUsedByASequence) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(true);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kPrefixCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
  const std::vector<int32_t> tokens(16, 7);
  std::vector<Block> cached = leaf.allocate(/*num_blocks=*/4);
  ASSERT_EQ(cached.size(), 4u);
  leaf.cache(tokens, cached);
  std::vector<Block> active =
      leaf.allocate_shared(Slice<int32_t>(tokens, /*size=*/8));
  ASSERT_EQ(active.size(), 2u);
  const std::vector<int32_t> active_ids = {active[0].id(), active[1].id()};
  leaf.deallocate(cached);
  cached.clear();
  EXPECT_EQ(leaf.num_used_blocks(), 2u);

  // Only the two idle blocks are evictable; rollback must restore any partial
  // allocation while preserving the active sequence's virtual addresses.
  EXPECT_TRUE(leaf.allocate(/*num_blocks=*/3).empty());
  EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(leaf.num_used_blocks(), 2u);
  EXPECT_EQ(active[0].id(), active_ids[0]);
  EXPECT_EQ(active[1].id(), active_ids[1]);
  EXPECT_TRUE(allocator.released_pages.empty());

  leaf.deallocate(active);
  active.clear();
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
  std::vector<Block> replacement = leaf.allocate(/*num_blocks=*/4);
  ASSERT_EQ(replacement.size(), 4u);
  EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(leaf.num_used_blocks(), 4u);
  leaf.deallocate(replacement);
  replacement.clear();
}

TEST(CompositeBlockManagerTest, VirtualPrefixHonorsPrecomputedHashAndResume) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(true);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kPrefixCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
  const std::vector<int32_t> tokens(12, 7);
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(),
                       tokens,
                       /*block_size=*/4,
                       hashes);
  std::vector<Block> cached = leaf.allocate(/*num_blocks=*/3);
  ASSERT_EQ(cached.size(), 3u);
  leaf.cache(tokens, cached, /*existed_shared_blocks_num=*/0, MMData(), hashes);
  leaf.deallocate(cached);
  cached.clear();

  std::vector<Block> first = leaf.allocate_shared(
      Slice<int32_t>(tokens, /*size=*/4), {}, MMData(), hashes);
  ASSERT_EQ(first.size(), 1u);
  std::vector<Block> resumed =
      leaf.allocate_shared(tokens, first, MMData(), hashes);
  ASSERT_EQ(resumed.size(), 3u);
  EXPECT_EQ(resumed.front().id(), first.front().id());
  leaf.deallocate(first);
  first.clear();
  EXPECT_EQ(leaf.num_used_blocks(), 3u);
  leaf.deallocate(resumed);
  resumed.clear();
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest,
     VirtualPrefixExactRepeatReleasesRecomputedBlockUsage) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .virtual_block_bytes(kVmmBlockBytes)
      .model_id(kPrefixCacheModel)
      .enable_vmm_kvcache(true)
      .enable_prefix_cache(true);
  CompositeBlockManager composite(
      build_composite_partitions(options, /*dp_rank=*/0, &allocator), options);
  BlockManager* manager = composite.leaf_of(BlockType::KV);
  const std::vector<int32_t> tokens(8, 1);
  std::vector<Block> blocks = manager->allocate(/*num_blocks=*/2);
  ASSERT_EQ(blocks.size(), 2u);
  manager->cache(tokens, blocks);
  manager->deallocate(blocks);
  blocks.clear();
  ASSERT_EQ(manager->num_used_blocks(), 0u);

  Sequence reader = MakeTestSequence(0, tokens);
  composite.allocate_shared_for_sequence(&reader);
  auto& state = reader.kv_state();
  ASSERT_EQ(state.num_blocks(BlockType::KV), 1u);
  EXPECT_EQ(manager->num_used_blocks(), 1u);
  EXPECT_EQ(state.kv_cache_tokens_num(), 4u);
  state.reset();
  EXPECT_EQ(manager->num_used_blocks(), 0u);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 2u);
}

TEST(CompositeBlockManagerTest, VirtualMemoryPoolReusesCompletedPromptPrefix) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  KVCacheManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .enable_prefix_cache(true)
      .virtual_block_bytes(16)
      .model_id(kPrefixCacheModel);
  KVCacheManager pool(options, /*dp_size=*/1, &allocator);
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  Sequence producer = MakeTestSequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&producer));
  producer.kv_state().set_kv_cache_tokens_num(tokens.size());
  const Slice<Block> produced = producer.kv_state().blocks(BlockType::KV);
  ASSERT_EQ(produced.size(), 3u);
  const std::vector<int32_t> prefix_ids = {produced[0].id(), produced[1].id()};
  pool.deallocate(&producer);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache()[0], 2u);

  Sequence consumer = MakeTestSequence(1, tokens);
  ASSERT_TRUE(pool.allocate(&consumer));
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(consumer.kv_state().shared_blocks_num(BlockType::KV), 2u);
  const Slice<Block> consumed = consumer.kv_state().blocks(BlockType::KV);
  ASSERT_EQ(consumed.size(), 3u);
  EXPECT_EQ(consumed[0].id(), prefix_ids[0]);
  EXPECT_EQ(consumed[1].id(), prefix_ids[1]);
  EXPECT_EQ(allocator.allocation_requests.size(), 1u);
  pool.deallocate_without_cache(&consumer);
}

TEST(CompositeBlockManagerTest,
     TotalCapacityChecksEveryAdmissionLeafInCompressedLayout) {
  const BlockManager::Options composite_options =
      MakeCompositeOptions(/*base_num_blocks=*/512,
                           /*block_size=*/kBaseBlockSize,
                           /*window_size=*/128,
                           /*max_seqs_per_batch=*/4);
  KVCacheManager::Options options;
  options.num_blocks(composite_options.num_blocks())
      .block_size(composite_options.block_size())
      .swa_blocks_per_seq(composite_options.swa_blocks_per_seq())
      .swa_num_blocks(composite_options.swa_num_blocks())
      .max_tokens_per_batch(composite_options.max_tokens_per_batch())
      .max_seqs_per_batch(composite_options.max_seqs_per_batch())
      .grouped_partitions(composite_options.grouped_partitions())
      .enable_prefix_cache(false);
  KVCacheManager pool(options);

  Sequence fits = MakeTestSequence(0, std::vector<int32_t>(49152, 1));
  Sequence exceeds_c128 = MakeTestSequence(1, std::vector<int32_t>(49153, 1));
  EXPECT_EQ(pool.check_cache_capacity({{&fits, 49152}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&exceeds_c128, 49153}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
}

TEST(CompositeBlockManagerTest,
     TotalCapacityExcludesVirtualMemoryPaddingBlock) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  KVCacheManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(16)
      .model_id("capacity-boundary");
  KVCacheManager pool(options, /*dp_size=*/1, &allocator);
  pool.reserve_virtual_memory_padding_blocks();

  Sequence fits = MakeTestSequence(0, std::vector<int32_t>(28, 1));
  Sequence exceeds = MakeTestSequence(1, std::vector<int32_t>(32, 1));
  EXPECT_EQ(pool.check_cache_capacity({{&fits, 28}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&exceeds, 32}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
}

TEST(CompositeBlockManagerTest,
     CacheCapacityCheckSeparatesCapacityFromCurrentHeadroom) {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  KVCacheManager pool(options);
  Sequence occupant = MakeTestSequence(0, std::vector<int32_t>(12, 1));
  Sequence candidate = MakeTestSequence(1, std::vector<int32_t>(28, 1));
  candidate.set_dp_rank(0);

  ASSERT_TRUE(pool.allocate(&occupant, /*num_tokens=*/12));
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 28}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 28}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 32}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);

  pool.deallocate_without_cache(&occupant);
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 28}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
}

TEST(CompositeBlockManagerTest,
     CacheCapacityCheckPreservesDecodeHeadroomPerResourcePool) {
  KVCacheManager::Options options;
  options.num_blocks(16).block_size(1).enable_prefix_cache(false);
  KVCacheManager pool(options);
  Sequence decode = MakeTestSequence(0, std::vector<int32_t>(10, 1));
  Sequence candidate = MakeTestSequence(1, std::vector<int32_t>(5, 1));
  candidate.set_dp_rank(0);

  ASSERT_TRUE(pool.allocate(&decode, /*num_tokens=*/10));
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 5}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(
      pool.check_cache_capacity({{&candidate, 5}},
                                CacheCapacityCheck::PRESERVE_DECODE_HEADROOM),
      CacheCapacityStatus::WAIT_FOR_CAPACITY);

  pool.deallocate_without_cache(&decode);
}

TEST(CompositeBlockManagerTest, CacheCapacityCheckKeepsReservationsRankLocal) {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  KVCacheManager pool(options, /*dp_size=*/2);
  Sequence admitted = MakeTestSequence(0, std::vector<int32_t>(16, 1));
  Sequence candidate = MakeTestSequence(1, std::vector<int32_t>(16, 1));
  admitted.set_dp_rank(0);
  candidate.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&admitted, /*num_tokens=*/4));
  const std::vector<KVCacheManager::KVCacheReservation> reservations = {
      {&admitted, 16}, {&candidate, 16}};
  EXPECT_EQ(pool.check_cache_capacity(reservations,
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);

  candidate.set_dp_rank(0);
  EXPECT_EQ(pool.check_cache_capacity(reservations,
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  EXPECT_FALSE(candidate.has_any_blocks());
  EXPECT_FALSE(candidate.kv_state().prefix_cache_matched());
  EXPECT_EQ(admitted.kv_state().num_blocks(BlockType::KV), 1u);
  EXPECT_EQ(pool.num_free_blocks(), (std::vector<size_t>{6, 7}));
  pool.deallocate_without_cache(&admitted);
}

TEST(CompositeBlockManagerTest,
     CacheCapacitySharesPhysicalPagesAcrossPartitionsPerRank) {
  // Supply only the mapping geometry and worker budgets. Both history
  // partitions use the actual growth plans and block occupancy.
  class PartitionedCache final : public KVCacheManager {
   public:
    using KVCacheManager::KVCacheManager;
    std::optional<CacheCapacitySnapshot> capacity_snapshot(
        int32_t dp_rank) const override {
      auto snapshot = KVCacheManager::capacity_snapshot(dp_rank);
      for (auto& partition : snapshot->partitions) {
        const bool fine = partition.token_stride == 4;
        partition.blocks.virtual_pages = CacheVirtualPageCapacity{
            .blocks_per_virtual_page = fine ? 4u : 2u,
            .physical_pages_per_virtual_page = fine ? 3u : 2u,
            .mapped_blocks = fine ? mapped_blocks : 0,
            .reserved_virtual_pages = fine ? 0 : reserved_pages,
            .available_physical_pages = available_pages.at(dp_rank)};
      }
      return snapshot;
    }
    std::vector<size_t> available_pages = {4, 5};
    size_t mapped_blocks = 0;
    size_t reserved_pages = 0;
  };

  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(false)
      .grouped_partitions(
          {PagedCachePartition({"shared", 0}, 4, false, components),
           PagedCachePartition({"shared", 1}, 8, false, components)});
  PartitionedCache pool(options, /*dp_size=*/2);
  Sequence first = MakeTestSequence(0, std::vector<int32_t>(8, 1));
  Sequence second = MakeTestSequence(1, std::vector<int32_t>(8, 2));
  first.set_dp_rank(0);
  second.set_dp_rank(0);
  const std::vector<KVCacheManager::KVCacheReservation> rows = {{&first, 8},
                                                                {&second, 8}};
  constexpr auto live = CacheCapacityCheck::AVAILABLE_CAPACITY;
  // Four fine blocks and two coarse blocks each fill one virtual page.
  // Each partition alone fits four physical pages, together they need five.
  EXPECT_EQ(pool.check_cache_capacity(rows, CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity(rows, live),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  pool.available_pages[0] = 5;
  EXPECT_EQ(pool.check_cache_capacity(rows, live),
            CacheCapacityStatus::CAN_ATTEMPT);
  second.set_dp_rank(1);
  EXPECT_EQ(pool.check_cache_capacity(rows, live),
            CacheCapacityStatus::CAN_ATTEMPT);
  pool.available_pages[0] = 4;
  EXPECT_EQ(pool.check_cache_capacity(rows, live),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);

  // The fine page is already mapped and the coarse page is prepaid.
  second.set_dp_rank(0);
  pool.mapped_blocks = 4;
  pool.available_pages[0] = 0;
  EXPECT_EQ(pool.check_cache_capacity(rows, live),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  pool.reserved_pages = 1;
  EXPECT_EQ(pool.check_cache_capacity(rows, live),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_FALSE(first.has_any_blocks());
  EXPECT_FALSE(second.has_any_blocks());
}

TEST(CompositeBlockManagerTest, SharedPrefixProtectsUnrelatedDecodeCapacity) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1, /*max_pages_per_dp=*/6);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 6);
  KVCacheManager::Options options;
  options.num_blocks(24)
      .block_size(1)
      .enable_prefix_cache(true)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(kVmmBlockBytes)
      .model_id(kPrefixCacheModel);
  KVCacheManager pool(options, /*dp_size=*/1, &allocator);
  pool.reserve_virtual_memory_padding_blocks();
  Sequence decode = MakeTestSequence(0, std::vector<int32_t>(23, 2));
  Sequence first = MakeTestSequence(1, std::vector<int32_t>(11, 1));
  Sequence second = MakeTestSequence(2, std::vector<int32_t>(12, 1));
  ASSERT_TRUE(pool.allocate(&decode, 10));
  ASSERT_TRUE(pool.allocate(&first, 10));
  first.kv_state().set_kv_cache_tokens_num(10);
  pool.publish_prefix(&first);
  pool.allocate_shared(&second);
  ASSERT_EQ(second.kv_state().shared_blocks_num(BlockType::KV), 10u);
  const std::vector<KVCacheManager::KVCacheReservation> rows = {{&first, 11},
                                                                {&second, 12}};
  // Both tails fit, but the ten unrelated decode blocks need one spare.
  EXPECT_EQ(
      pool.check_cache_capacity(rows, CacheCapacityCheck::AVAILABLE_CAPACITY),
      CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity(
                rows, CacheCapacityCheck::PRESERVE_DECODE_HEADROOM),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  pool.release_prefill_match(&second);
  EXPECT_FALSE(second.has_any_blocks());
  EXPECT_EQ(first.kv_cache_tokens_num(), 10u);
  pool.deallocate_without_cache(&first);
  EXPECT_EQ(pool.num_used_blocks().front(), 10u);
  // Decode can now reclaim all ten aliases within the same page budget.
  ASSERT_TRUE(pool.allocate(&decode, 23));
  pool.deallocate_without_cache(&decode);
}

TEST(CompositeBlockManagerTest,
     CacheCapacityCheckWaitsForRequiredRecurrentState) {
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(false)
      .enable_linear_state(true)
      .linear_state_num_slots(2);
  KVCacheManager pool(options);
  Sequence occupant = MakeTestSequence(0, std::vector<int32_t>(8, 1));
  Sequence candidate = MakeTestSequence(1, std::vector<int32_t>(8, 2));
  candidate.set_dp_rank(0);
  ASSERT_TRUE(pool.allocate(&occupant, /*num_tokens=*/4));
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 8}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  EXPECT_FALSE(pool.allocate(&candidate, /*num_tokens=*/8));
  pool.deallocate_without_cache(&occupant);
  EXPECT_EQ(pool.check_cache_capacity({{&candidate, 8}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  ASSERT_TRUE(pool.allocate(&candidate, /*num_tokens=*/8));
  pool.deallocate_without_cache(&candidate);
}

TEST(CompositeBlockManagerTest,
     CacheCapacityCheckDoesNotRequireOptionalRecurrentCheckpoint) {
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(true)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(2);
  KVCacheManager pool(options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(12, 1));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const auto requirements =
      pool.cache_growth_requirements(sequence, /*num_tokens=*/8, /*dp_rank=*/0);
  ASSERT_TRUE(requirements.has_value());
  const auto state =
      std::find_if(requirements->partitions.begin(),
                   requirements->partitions.end(),
                   [](const CachePartitionGrowthRequirements& partition) {
                     return partition.retention == CacheRetention::RECURRENT;
                   });
  ASSERT_NE(state, requirements->partitions.end());
  EXPECT_EQ(state->growth.additional_blocks, 0u);
  EXPECT_EQ(state->growth.optional_blocks, 1u);
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 8}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/8));
  pool.deallocate_without_cache(&sequence);
}

TEST(CompositeBlockManagerTest,
     CacheCapacityCheckDoesNotReserveWindowHistoryAcrossChunks) {
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  KVCacheManager::Options options;
  options.num_blocks(32)
      .block_size(4)
      .swa_num_blocks(3)
      .swa_blocks_per_seq(2)
      .enable_prefix_cache(false)
      .grouped_partitions({PagedCachePartition(
          {"window-admission", 0}, 4, false, components, 1, 4)});
  KVCacheManager pool(options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(64, 1));
  sequence.set_dp_rank(0);
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 64}},
                                      CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  constexpr auto live = CacheCapacityCheck::AVAILABLE_CAPACITY;
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 64, 8}}, live),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 64, 12}}, live),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/8));
  sequence.kv_state().set_kv_cache_tokens_num(8);
  {
    const Block pinned = sequence.kv_state().blocks(BlockType::SWA).front();
    EXPECT_EQ(pool.check_cache_capacity({{&sequence, 64, 12}}, live),
              CacheCapacityStatus::WAIT_FOR_CAPACITY);
  }
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 64, 12}}, live),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_TRUE(sequence.kv_state().blocks(BlockType::SWA).front().is_valid());
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/12));
  EXPECT_FALSE(sequence.kv_state().blocks(BlockType::SWA).front().is_valid());
  pool.deallocate_without_cache(&sequence);
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryAdmissionTracksLiveGrowthPerDpRank) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/2, /*max_pages_per_dp=*/3);
  KVCacheManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(16)
      .model_id(kInjectedCacheModel);
  KVCacheManager pool(options, /*dp_size=*/2, &allocator);

  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/0), 0u);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/1), 0u);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 1);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/0), 3u);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/1), 0u);

  // Live growth is capped by the logical arena and remains specific to a DP
  // group. Losing headroom must lower admission before another allocation.
  allocator.set_admission_page_limit(/*dp_rank=*/0, 3);
  allocator.set_admission_page_limit(/*dp_rank=*/1, 1);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/0), 7u);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/1), 3u);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 0);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/0), 0u);
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/1), 3u);
  // Route to a rank with real headroom even though both virtual arenas have
  // the same logical size and neither owns blocks yet.
  EXPECT_EQ(pool.select_dp_rank(), 1);
  EXPECT_TRUE(allocator.allocation_requests.empty());
}

TEST(CompositeBlockManagerTest,
     PhysicalPoolRetainsConfiguredAdmissionCapacity) {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  KVCacheManager pool(options, /*dp_size=*/2);

  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/0), pool.num_blocks());
  EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/1), pool.num_blocks());
}

TEST(CompositeBlockManagerTest, ConcurrentAdapterPreservesVirtualAdmission) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1, /*max_pages_per_dp=*/2);
  BlockManager::Options options;
  options.num_blocks(16).block_size(4);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kInjectedCacheModel);
  auto leaf =
      std::make_unique<VmmKVBlockManager>(options, allocator, /*dp_rank=*/0);
  ConcurrentBlockManagerImpl manager(std::move(leaf));

  EXPECT_EQ(manager.admission_capacity(), 0u);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 1);
  EXPECT_EQ(manager.admission_capacity(), 3u);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 0);
  EXPECT_EQ(manager.admission_capacity(), 0u);
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryAllocationFailurePreservesLiveBlocks) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 2);
  BlockManager::Options options;
  options.num_blocks(16).block_size(4);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kInjectedCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
  std::vector<Block> held = leaf.allocate(/*num_blocks=*/1);
  ASSERT_EQ(held.size(), 1u);

  // Roll back only this allocation's three partial blocks. The live block
  // must keep its page mapped until its original owner releases it.
  EXPECT_TRUE(leaf.allocate(/*num_blocks=*/4).empty());
  EXPECT_EQ(leaf.num_used_blocks(), 1u);
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kInjectedCacheModel, /*dp_rank=*/0),
      1u);
  EXPECT_TRUE(allocator.released_pages.empty());
  held.clear();
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kInjectedCacheModel, /*dp_rank=*/0),
      0u);
  EXPECT_EQ(allocator.released_pages.size(), 1u);
}

TEST(CompositeBlockManagerTest, VirtualMemoryRejectsDoubleFreeAfterPageDetach) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(16).block_size(4);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kInjectedCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);
  std::vector<Block> blocks = leaf.allocate(/*num_blocks=*/1);
  ASSERT_EQ(blocks.size(), 1u);
  const int32_t block_id = blocks.front().id();
  blocks.clear();
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
  EXPECT_EQ(
      allocator.get_num_inuse_virt_pages(kInjectedCacheModel, /*dp_rank=*/0),
      0u);
  ASSERT_EQ(allocator.released_pages.size(), 1u);

  // The page-state object is already gone, so the manager must reject a
  // second release before it can reach page-state ownership checks.
  EXPECT_DEATH(leaf.free(block_id),
               "Page 0 not found in avail_pages or full_pages");
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryAllocatorWaitsAllowLocalBlockQueries) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  BlockManager::Options options;
  options.num_blocks(16).block_size(4);
  options.virtual_block_bytes(kVmmBlockBytes).model_id(kInjectedCacheModel);
  VmmKVBlockManager leaf(options, allocator, /*dp_rank=*/0);

  std::thread observer;
  const auto check_local_query = [&] {
    std::promise<void> completed;
    auto result = completed.get_future();
    observer = std::thread([&leaf, completed = std::move(completed)]() mutable {
      leaf.num_used_blocks();
      completed.set_value();
    });
    // Return even on failure so the operation can release an incorrectly held
    // lock, allowing the observer to join without hanging the test process.
    EXPECT_EQ(result.wait_for(std::chrono::seconds(2)),
              std::future_status::ready);
  };

  allocator.before_allocate = check_local_query;
  std::vector<Block> blocks = leaf.allocate(/*num_blocks=*/4);
  observer.join();
  ASSERT_EQ(blocks.size(), 4u);
  allocator.before_allocate = {};

  allocator.before_free = check_local_query;
  blocks.clear();
  observer.join();
  allocator.before_free = {};

  allocator.before_available = check_local_query;
  leaf.num_free_blocks();
  observer.join();
  leaf.admission_capacity();
  observer.join();
  allocator.before_available = {};
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryPrefixCachePublishesOnlyCompleteChunkBlocks) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  auto manager = make_vmm_prefix_manager(allocator);
  const std::vector<int32_t> tokens(13, 7);
  std::vector<Block> blocks = manager->allocate(/*num_blocks=*/3);
  ASSERT_EQ(blocks.size(), 3u);

  manager->cache(Slice<int32_t>(tokens, /*size=*/6), blocks);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 1u);
  manager->cache(Slice<int32_t>(tokens, /*size=*/9),
                 blocks,
                 /*existed_shared_blocks_num=*/1);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 2u);
  manager->cache(tokens, blocks, /*existed_shared_blocks_num=*/2);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 3u);

  std::vector<Block> first =
      manager->allocate_shared(Slice<int32_t>(tokens, /*size=*/6));
  ASSERT_EQ(first.size(), 1u);
  std::vector<Block> resumed = manager->allocate_shared(tokens, first);
  ASSERT_EQ(resumed.size(), 3u);
  for (size_t index = 0; index < resumed.size(); ++index) {
    EXPECT_EQ(resumed[index].id(), blocks[index].id());
  }
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryPrefixCachePreservesBlocksHeldByTransferLease) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  auto manager = make_vmm_prefix_manager(allocator);
  const std::vector<int32_t> tokens(16, 7);
  std::vector<Block> blocks = manager->allocate(/*num_blocks=*/4);
  ASSERT_EQ(blocks.size(), 4u);
  manager->cache(tokens, blocks);
  std::optional<KVCacheBlockLease> transfer_lease;
  transfer_lease.emplace(blocks);
  manager->release(blocks);

  EXPECT_EQ(manager->num_used_blocks(), 4u);
  EXPECT_EQ(manager->num_free_blocks(), 0u);
  EXPECT_TRUE(manager->allocate(/*num_blocks=*/1).empty());
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 4u);
  EXPECT_TRUE(allocator.released_pages.empty());
  transfer_lease.reset();
  EXPECT_EQ(manager->num_used_blocks(), 0u);
  EXPECT_EQ(manager->num_free_blocks(), 3u);
  EXPECT_EQ(manager->allocate(/*num_blocks=*/1).size(), 1u);
}

TEST(CompositeBlockManagerTest, SequenceResetReleasesCachedVirtualBlocks) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  auto manager = make_vmm_prefix_manager(allocator);
  const std::vector<int32_t> tokens(16, 7);
  std::vector<Block> blocks = manager->allocate(/*num_blocks=*/4);
  ASSERT_EQ(blocks.size(), 4u);
  manager->cache(tokens, blocks);
  Sequence sequence = MakeTestSequence(/*index=*/0, tokens);
  sequence.kv_state().add_blocks(BlockType::KV, blocks);
  blocks.clear();

  sequence.reset();

  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  EXPECT_EQ(manager->num_used_blocks(), 0u);
  EXPECT_EQ(manager->num_free_blocks(), 3u);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 4u);
  EXPECT_TRUE(allocator.released_pages.empty());
  std::vector<Block> pressure = manager->allocate(/*num_blocks=*/4);
  ASSERT_EQ(pressure.size(), 4u);
  EXPECT_EQ(manager->num_blocks_in_prefix_cache(), 0u);
  manager->release(pressure);
  EXPECT_EQ(manager->num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest,
     VirtualMemoryPrefixCacheSeparatesImagesWithIdenticalTokenIds) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/1);
  auto manager = make_vmm_prefix_manager(allocator);
  const std::vector<int32_t> tokens(12, 7);
  MMData mm_data;
  auto& image = mm_data.add(MMType::IMAGE);
  image.mutable_state().mutable_token_pos() = {4, 4};
  image.mutable_state().mutable_schedule_data().key.data[0] = 1;
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(mm_data,
                       tokens,
                       /*block_size=*/4,
                       hashes);
  std::vector<Block> blocks = manager->allocate(/*num_blocks=*/3);
  ASSERT_EQ(blocks.size(), 3u);
  manager->cache(
      tokens, blocks, /*existed_shared_blocks_num=*/0, mm_data, hashes);

  EXPECT_EQ(manager->allocate_shared(tokens, {}, mm_data).size(), 3u);
  EXPECT_EQ(manager->allocate_shared(tokens, {}, mm_data, hashes).size(), 3u);
  image.mutable_state().mutable_schedule_data().key.data[0] = 2;
  std::vector<Block> different_image =
      manager->allocate_shared(tokens, {}, mm_data);
  ASSERT_EQ(different_image.size(), 1u);
  EXPECT_EQ(different_image.front().id(), blocks.front().id());
}

namespace {

CompositeBlockManager make_linear_manager(BlockManager::Options options,
                                          bool concurrent = false) {
  std::unique_ptr<BlockManager> leaf =
      std::make_unique<LinearStateBlockManager>(options);
  if (concurrent) {
    leaf = std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
  }
  const CachePartitionId id = leaf->partition_id();
  CompositeBlockManager::PartitionMap partitions;
  partitions.emplace(
      id,
      CompositeBlockManager::LeafEntry{.leaf = std::move(leaf),
                                       .participates_in_admission = false,
                                       .legacy_type = BlockType::LINEAR});
  return CompositeBlockManager(std::move(partitions), std::move(options));
}

class LinearStateWindowTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override { stopping_checker_.set_max_generated_tokens(256); }

  std::unique_ptr<CompositeBlockManager> make_manager(
      uint32_t slots = 16,
      uint32_t kv_blocks = 32,
      uint32_t speculative_tokens = 0,
      bool concurrent = false,
      int32_t chunk_stride = 4) {
    BlockManager::Options options;
    options.num_blocks(kv_blocks)
        .block_size(2)
        .enable_linear_state(true)
        .linear_state_chunk_stride(chunk_stride)
        .linear_state_num_slots(slots)
        .num_speculative_tokens(speculative_tokens)
        .enable_disagg_pd(concurrent)
        .enable_prefix_cache(GetParam());
    return std::make_unique<CompositeBlockManager>(
        build_composite_partitions(options), options);
  }

  Sequence make_sequence(size_t index,
                         const std::vector<int32_t>& prompt_token_ids,
                         bool enable_schedule_overlap = false,
                         bool is_graph_warmup = false) {
    SequenceParams sequence_params;
    sequence_params.seq_capacity = 8192;
    sequence_params.stopping_checker = &stopping_checker_;
    sequence_params.sampling_param = &sampling_param_;
    sequence_params.skip_special_tokens = true;
    sequence_params.echo = false;
    sequence_params.logprobs = false;
    sequence_params.enable_schedule_overlap = enable_schedule_overlap;
    sequence_params.is_graph_warmup = is_graph_warmup;
    IncrementalDecoder decoder("", 1, false, false);
    return Sequence(index,
                    prompt_token_ids,
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    sequence_params);
  }

 private:
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
};

}  // namespace

TEST_P(LinearStateWindowTest, DecodeReceiverRetainsOnlyItsLatestDeviceSlot) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    auto manager = make_linear_manager(
        BlockManager::Options{.num_blocks_ = 4,
                              .block_size_ = 4,
                              .enable_prefix_cache_ = GetParam(),
                              .instance_is_decode_ = true},
        concurrent);
    BlockManager& leaf = *manager.leaf_of(BlockType::LINEAR);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(12, 7));
    KVCacheState& host = sequence.host_kv_state();
    host.add_blocks(BlockType::LINEAR, leaf.allocate(/*num_blocks=*/1));
    const int32_t host_id = host.blocks(BlockType::LINEAR).back().id();

    ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/12));
    KVCacheState& state = sequence.kv_state();
    ASSERT_EQ(state.num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(state.blocks(BlockType::LINEAR).back().manager(), &leaf);
    state.add_blocks(BlockType::LINEAR, leaf.allocate(/*num_blocks=*/1));
    const int32_t received_id = state.blocks(BlockType::LINEAR).back().id();

    ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/13));
    ASSERT_EQ(state.num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.get_linear_state_slot_id(), received_id);
    ASSERT_EQ(host.num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(host.blocks(BlockType::LINEAR).back().id(), host_id);
    EXPECT_EQ(leaf.num_used_blocks(), 2u);
    host.reset();
    manager.deallocate_for_sequence(&sequence);
    EXPECT_EQ(leaf.num_used_blocks(), 0u);
    EXPECT_EQ(leaf.num_free_blocks(), leaf.num_total_blocks());
  }
}

TEST_P(LinearStateWindowTest, DecodeReceiverReusesSlotAcrossPrefillAndDecode) {
  for (const size_t prompt_length : {12u, 13u}) {
    SCOPED_TRACE(prompt_length);
    auto manager = make_linear_manager(
        BlockManager::Options{.num_blocks_ = 3,
                              .block_size_ = 4,
                              .enable_prefix_cache_ = GetParam(),
                              .instance_is_decode_ = true});
    BlockManager& leaf = *manager.leaf_of(BlockType::LINEAR);
    Sequence sequence =
        make_sequence(0, std::vector<int32_t>(prompt_length, 7));
    ASSERT_TRUE(manager.allocate_sequence(&sequence, prompt_length));
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    const int32_t received_id = sequence.get_linear_state_slot_id();
    ASSERT_TRUE(manager.allocate_sequence(&sequence, prompt_length));
    EXPECT_EQ(sequence.get_linear_state_slot_id(), received_id);

    sequence.kv_state().set_kv_cache_tokens_num(prompt_length);
    sequence.append_token(Token(/*id=*/8));
    ASSERT_TRUE(manager.allocate_sequence(&sequence, prompt_length + 1));
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.get_linear_state_slot_id(), received_id);
    EXPECT_EQ(leaf.num_used_blocks(), 1u);
    EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 0u);
    manager.deallocate_for_sequence(&sequence);
    EXPECT_EQ(leaf.num_used_blocks(), 0u);
  }
}

TEST_P(LinearStateWindowTest, DecodeReceiverNeedsOnlyOneAvailableSlot) {
  BlockManager::Options options;
  options.num_blocks(32)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(3)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager* linear_leaf = manager.leaf_of(BlockType::LINEAR);
  auto held_slots = linear_leaf->allocate(2);
  ASSERT_EQ(held_slots.size(), 2u);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(11, 7));
  EXPECT_FALSE(manager.allocate_sequence(&sequence, 11));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);

  held_slots.pop_back();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 11));
  const int32_t received_id = sequence.get_linear_state_slot_id();
  EXPECT_EQ(linear_leaf->num_free_blocks(), 0u);
  sequence.kv_state().set_kv_cache_tokens_num(11);
  sequence.append_token(Token(/*id=*/8));
  for (const size_t target : {12u, 13u, 16u, 24u}) {
    ASSERT_TRUE(manager.allocate_sequence(&sequence, target));
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.get_linear_state_slot_id(), received_id);
    EXPECT_EQ(sequence.kv_cache_tokens_num(), 11u);
  }
  manager.deallocate_for_sequence(&sequence);
  EXPECT_EQ(linear_leaf->num_used_blocks(), 1u);
}

TEST_P(LinearStateWindowTest, PrefillCheckpointsDoNotAliasLiveState) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  int32_t previous_id = -1;
  for (size_t output_index = 0; output_index < 4; ++output_index) {
    const size_t target = std::min((output_index + 1) * 4, size_t{13});
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    const bool rotated = GetParam() && output_index > 0;
    ASSERT_EQ(blocks.size(), rotated ? 2u : 1u);
    EXPECT_EQ(sequence.get_linear_state_slot_id(), blocks.back().id());
    if (rotated) {
      EXPECT_EQ(blocks.front().id(), previous_id);
      EXPECT_NE(blocks.back().id(), previous_id);
      EXPECT_EQ(XXH3Key(blocks.front().get_immutable_hash_value()),
                sequence.linear_state_hashes()[output_index - 1]);
    } else if (previous_id >= 0) {
      EXPECT_EQ(blocks.back().id(), previous_id);
    }
    const int32_t output_id = blocks.back().id();
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR),
              GetParam() ? output_index : 0u);
    sequence.kv_state().set_kv_cache_tokens_num(target);
    manager->publish_prefix(&sequence);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR),
              GetParam() ? output_index : 0u);
    previous_id = output_id;
  }
  sequence.append_token(Token(/*id=*/8));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, sequence.num_tokens()));
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(blocks.size(), 1u);
  EXPECT_EQ(blocks.back().id(), previous_id);
  manager->deallocate_for_sequence(&sequence);
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, PoolPressureKeepsPrivatePrefillProgressing) {
  auto manager = make_manager(GetParam() ? 3 : 2);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 8));
  sequence.kv_state().set_kv_cache_tokens_num(8);
  const int32_t source_id = sequence.get_linear_state_slot_id();
  std::optional<KVCacheBlockLease> retained_old_read;
  if (GetParam()) {
    retained_old_read.emplace(std::vector<Block>{
        sequence.kv_state().blocks(BlockType::LINEAR).front()});
  }
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 12));
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(blocks.size(), 1u);
  EXPECT_EQ(blocks.back().id(), source_id);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR),
            GetParam() ? 1u : 0u);
  sequence.kv_state().set_kv_cache_tokens_num(12);
  if (retained_old_read.has_value()) {
    retained_old_read.reset();
  }
  manager->deallocate_for_sequence(&sequence);
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, PoolPressureCannotOverwriteSharedPrefillSource) {
  auto manager = make_manager(/*slots=*/2);
  BlockManager& leaf = *manager->leaf_of(BlockType::LINEAR);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(9, 7));
  KVCacheState& state = sequence.kv_state();
  ASSERT_TRUE(manager->allocate_sequence(&sequence, /*num_tokens=*/4));
  state.set_kv_cache_tokens_num(4);
  const int32_t source_id = sequence.get_linear_state_slot_id();
  Block retained_source = state.blocks(BlockType::LINEAR).back();
  ASSERT_EQ(leaf.num_free_blocks(), 0u);

  EXPECT_EQ(manager->allocate_sequence(&sequence, /*num_tokens=*/8),
            !GetParam());
  EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
  EXPECT_EQ(state.blocks(BlockType::LINEAR).back().ref_count(), 2u);
  EXPECT_EQ(state.num_cached_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 0u);

  retained_source = Block();
  ASSERT_TRUE(manager->allocate_sequence(&sequence, /*num_tokens=*/8));
  EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
  EXPECT_EQ(state.num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(state.num_cached_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(leaf.num_blocks_in_prefix_cache(), 0u);
  manager->deallocate_for_sequence(&sequence);
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest,
       WarmupReusesPrivateSlotWithoutPublishingCheckpoint) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0,
                                    std::vector<int32_t>(9, 7),
                                    /*enable_schedule_overlap=*/false,
                                    /*is_graph_warmup=*/true);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const int32_t source_id = sequence.get_linear_state_slot_id();
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 8));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(sequence.linear_state_hashes().size(), 0u);
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_blocks_in_prefix_cache(),
            0u);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, LaterShortagePreservesCheckpointAndLiveWindow) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    BlockManager::Options options;
    options.num_blocks(32)
        .block_size(2)
        .enable_linear_state(true)
        .linear_state_chunk_stride(4)
        .linear_state_num_slots(3)
        .enable_disagg_pd(concurrent)
        .enable_prefix_cache(GetParam());
    auto leaves = build_composite_partitions(options);
    BlockManager::Options later_options;
    later_options.num_blocks(4)
        .block_size(4)
        .block_type(BlockType::C1)
        .enable_prefix_cache(false);
    auto later_leaf = std::make_unique<BlockManagerImpl>(later_options);
    const auto later_id = later_leaf->partition_id();
    leaves.emplace(
        later_id,
        CompositeBlockManager::LeafEntry{.leaf = std::move(later_leaf),
                                         .legacy_type = BlockType::C1});
    CompositeBlockManager manager(std::move(leaves), options);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
    ASSERT_TRUE(manager.allocate_sequence(&sequence, 4));
    sequence.kv_state().set_kv_cache_tokens_num(4);
    ASSERT_TRUE(manager.allocate_sequence(&sequence, 8));
    sequence.kv_state().set_kv_cache_tokens_num(8);
    KVCacheState& state = sequence.kv_state();
    std::vector<int32_t> before;
    before.reserve(state.num_blocks(BlockType::LINEAR));
    for (const Block& block : state.blocks(BlockType::LINEAR)) {
      before.emplace_back(block.id());
    }
    const auto published = state.num_cached_blocks();
    BlockManager* later = manager.leaf_of(BlockType::C1);
    std::vector<Block> held = later->allocate(1);
    ASSERT_EQ(held.size(), 1u);
    BlockManager& linear = *manager.leaf_of(BlockType::LINEAR);
    const size_t linear_used = linear.num_used_blocks();
    const size_t full_used = manager.leaf_of(BlockType::KV)->num_used_blocks();

    EXPECT_FALSE(manager.allocate_sequence(&sequence, 12));
    ASSERT_EQ(state.num_blocks(BlockType::LINEAR), before.size());
    for (size_t index = 0; index < before.size(); ++index) {
      EXPECT_EQ(state.blocks(BlockType::LINEAR)[index].id(), before[index]);
    }
    EXPECT_EQ(state.num_cached_blocks(), published);
    EXPECT_EQ(state.kv_cache_tokens_num(), 8u);
    EXPECT_EQ(linear.num_used_blocks(), linear_used);
    EXPECT_EQ(manager.leaf_of(BlockType::KV)->num_used_blocks(), full_used);
    // Reclaiming an older checkpoint may remove it from the index. The live
    // source must remain private until every partition can commit.
    const auto failed_entries = linear.prefix_cache_entries();
    EXPECT_EQ(state.blocks(BlockType::LINEAR).back().ref_count(), 1u);
    EXPECT_TRUE(std::none_of(failed_entries.begin(),
                             failed_entries.end(),
                             [&](const PrefixCacheEntry& entry) {
                               return entry.block_id == before.back();
                             }));

    held.clear();
    ASSERT_TRUE(manager.allocate_sequence(&sequence, 12));
    EXPECT_EQ(state.num_cached_blocks(BlockType::LINEAR), GetParam() ? 2u : 0u);
    EXPECT_EQ(state.num_blocks(BlockType::LINEAR), GetParam() ? 2u : 1u);
    EXPECT_EQ(state.kv_cache_tokens_num(), 8u);
    if (GetParam()) {
      const auto entries = linear.prefix_cache_entries();
      ASSERT_GE(sequence.linear_state_hashes().size(), 2u);
      EXPECT_TRUE(std::any_of(
          entries.begin(), entries.end(), [&](const PrefixCacheEntry& entry) {
            return entry.block_id == before.back() &&
                   entry.hash == sequence.linear_state_hashes()[1];
          }));
      EXPECT_NE(sequence.get_linear_state_slot_id(), before.back());
    }
    manager.deallocate_for_sequence(&sequence);
  }
}

TEST_P(LinearStateWindowTest,
       AbandonedReservationReturnsResourcesWithoutMounting) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    auto manager = make_manager(/*slots=*/4,
                                /*kv_blocks=*/32,
                                /*speculative_tokens=*/0,
                                concurrent);
    BlockManager& leaf = *manager->leaf_of(BlockType::LINEAR);
    {
      auto first = leaf.reserve_recurrent_slot({});
      ASSERT_TRUE(first.has_value());
      auto second = leaf.reserve_recurrent_slot({});
      ASSERT_TRUE(second.has_value());
      ASSERT_EQ(leaf.num_used_blocks(), 2u);
      first = std::move(second);
      EXPECT_EQ(leaf.num_used_blocks(), 1u);
    }
    EXPECT_EQ(leaf.num_used_blocks(), 0u);
    EXPECT_EQ(leaf.num_free_blocks(), leaf.num_total_blocks());
    Sequence sequence = make_sequence(0, std::vector<int32_t>(9, 7));
    ASSERT_TRUE(manager->allocate_sequence(&sequence, /*num_tokens=*/4));
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().manager(),
              &leaf);
    manager->deallocate_for_sequence(&sequence);
  }
}

TEST_P(LinearStateWindowTest, KvFailureDoesNotChangeLinearWindow) {
  auto manager = make_manager(16, 3);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const int32_t source_id = sequence.get_linear_state_slot_id();
  EXPECT_FALSE(manager->allocate_sequence(&sequence, 8));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_used_blocks(), 1u);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, PartialKvGrowthReleasesOnlyNewBlocks) {
  class PartialGrowthBlockManager final : public BlockManagerImpl {
   public:
    explicit PartialGrowthBlockManager(const BlockManager::Options& options)
        : BlockManagerImpl(options) {}

    std::vector<Block> allocate(size_t num_blocks,
                                SlabPlacement* placement) override {
      return BlockManagerImpl::allocate(std::min(num_blocks, size_t{2}),
                                        placement);
    }
  };

  BlockManager::Options options;
  options.num_blocks(32)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(3)
      .enable_prefix_cache(GetParam());
  auto leaves = build_composite_partitions(options);
  for (auto& [id, leaf_entry] : leaves) {
    if (leaf_entry.legacy_type == BlockType::KV) {
      leaf_entry.leaf = std::make_unique<PartialGrowthBlockManager>(
          leaf_entry.leaf->options());
      break;
    }
  }
  CompositeBlockManager manager(std::move(leaves), options);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(11, 7));
  BlockManager& kv = *manager.leaf_of(BlockType::KV);
  sequence.add_blocks(BlockType::KV, kv.allocate(2));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const int32_t last_id = sequence.kv_state().blocks(BlockType::KV).back().id();
  const size_t free_before = kv.num_free_blocks();

  // Only two of the three requested blocks are returned.
  EXPECT_FALSE(manager.allocate_sequence(&sequence, 10));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(manager.leaf_of(BlockType::LINEAR)->num_used_blocks(), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV).back().id(), last_id);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 4u);
  EXPECT_EQ(kv.num_used_blocks(), 2u);
  EXPECT_EQ(kv.num_free_blocks(), free_before);

  sequence.add_blocks(BlockType::KV, kv.allocate(2));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 8));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  manager.deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, PrefillCapacityIsIndependentOfCheckpointStride) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  for (const size_t target : {3u, 5u, 8u, 13u}) {
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR),
              GetParam() && target == 13 ? 2u : 1u);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR),
              GetParam() && target == 13 ? 2u : 0u);
    sequence.kv_state().set_kv_cache_tokens_num(target);
  }
  manager->deallocate_for_sequence(&sequence);

  Sequence full_prefill = make_sequence(1, std::vector<int32_t>(13, 8));
  ASSERT_TRUE(manager->allocate_sequence(&full_prefill, 16));
  EXPECT_EQ(full_prefill.kv_state().num_blocks(BlockType::LINEAR), 1u);
  manager->deallocate_for_sequence(&full_prefill);
}

TEST_P(LinearStateWindowTest, PrefillRotatesOnlyAtCheckpointBoundaries) {
  auto manager = make_manager(3);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  int32_t previous_write_id = -1;
  for (const size_t target : {3u, 5u, 8u, 12u, 13u}) {
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    const bool rotated = GetParam() && previous_write_id >= 0 && target >= 12;
    ASSERT_EQ(blocks.size(), rotated ? 2u : 1u);
    if (rotated) {
      EXPECT_EQ(blocks.front().id(), previous_write_id);
      EXPECT_NE(blocks.front().id(), blocks.back().id());
    } else if (previous_write_id >= 0) {
      EXPECT_EQ(blocks.back().id(), previous_write_id);
    }
    previous_write_id = blocks.back().id();
    sequence.kv_state().set_kv_cache_tokens_num(target);
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR),
              rotated ? 2u : 1u);
  }
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, PrefillAdvancesWithOneUsableSlot) {
  auto manager = make_manager(2);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  int32_t source_id = -1;
  for (const size_t target : {4u, 8u, 12u, 13u}) {
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(blocks.size(), 1u);
    if (source_id < 0) {
      source_id = sequence.get_linear_state_slot_id();
    }
    EXPECT_EQ(blocks.back().id(), source_id);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR), 0u);
    sequence.kv_state().set_kv_cache_tokens_num(target);
  }
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_used_blocks(), 1u);
  manager->deallocate_for_sequence(&sequence);
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, DecodeReusesOneSlotAcrossCheckpointBoundaries) {
  for (const int32_t stride : {1, 4, 8}) {
    for (const uint32_t speculative_tokens : {0u, 3u, 8u}) {
      for (const bool concurrent : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << stride << ", " << speculative_tokens << ", "
                     << concurrent);
        auto manager =
            make_manager(2, 256, speculative_tokens, concurrent, stride);
        Sequence sequence = make_sequence(0, {7, 7, 7});
        ASSERT_TRUE(manager->allocate_sequence(&sequence, 3));
        const int32_t slot_id = sequence.get_linear_state_slot_id();
        sequence.kv_state().set_kv_cache_tokens_num(3);
        sequence.append_token(Token(/*id=*/8));
        for (size_t step = 0; step < 24; ++step) {
          const size_t target = sequence.num_tokens() + speculative_tokens;
          for (size_t retry = 0; retry < 2; ++retry) {
            ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
            ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
            EXPECT_EQ(sequence.get_linear_state_slot_id(), slot_id);
          }
          sequence.kv_state().set_kv_cache_tokens_num(sequence.num_tokens());
          for (size_t accepted = 0; accepted <= speculative_tokens;
               ++accepted) {
            sequence.append_token(Token(/*id=*/8));
          }
        }
        BlockManager* leaf = manager->leaf_of(BlockType::LINEAR);
        EXPECT_EQ(leaf->num_used_blocks(), 1u);
        EXPECT_EQ(leaf->num_blocks_in_prefix_cache(), 0u);
        manager->deallocate_for_sequence(&sequence);
        EXPECT_EQ(leaf->num_used_blocks(), 0u);
      }
    }
  }
}

TEST_P(LinearStateWindowTest, FlatPrefixMountRestoresCachedTokens) {
  BlockManager::Options options;
  options.num_blocks(32).block_size(2).enable_prefix_cache(GetParam());
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence producer = make_sequence(0, std::vector<int32_t>(8, 7));
  ASSERT_TRUE(manager.allocate_sequence(&producer, 8));
  producer.kv_state().set_kv_cache_tokens_num(8);
  manager.deallocate_for_sequence(&producer);
  Sequence consumer = make_sequence(1, std::vector<int32_t>(8, 7));
  manager.allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 6u : 0u);
  manager.deallocate_for_sequence(&consumer);
}

TEST_P(LinearStateWindowTest, PrefixMountIsSparseAndMatchedOnlyOnce) {
  auto manager = make_manager();
  Sequence producer = make_sequence(0, std::vector<int32_t>(13, 7));
  for (const size_t target : {4, 8, 12, 13}) {
    ASSERT_TRUE(manager->allocate_sequence(&producer, target));
    producer.kv_state().set_kv_cache_tokens_num(target);
  }
  manager->deallocate_for_sequence(&producer);
  Sequence consumer = make_sequence(1, std::vector<int32_t>(13, 7));
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 12u : 0u);
  EXPECT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            GetParam() ? 3u : 0u);
  const int32_t source_id = consumer.get_linear_state_slot_id();
  if (GetParam()) {
    const Slice<Block> blocks = consumer.kv_state().blocks(BlockType::LINEAR);
    EXPECT_FALSE(blocks[0].is_valid());
    EXPECT_FALSE(blocks[1].is_valid());
  }
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.get_linear_state_slot_id(), source_id);
  ASSERT_TRUE(manager->allocate_sequence(&consumer, GetParam() ? 13 : 4));
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            GetParam() ? 2u : 1u);
  if (GetParam()) {
    EXPECT_EQ(consumer.kv_state().blocks(BlockType::LINEAR).front().id(),
              source_id);
  }
  consumer.kv_state().set_kv_cache_tokens_num(GetParam() ? 13 : 4);
  EXPECT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            GetParam() ? 2u : 1u);
  manager->deallocate_for_sequence(&consumer);
  consumer.reset();
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 12u : 0u);
  manager->deallocate_for_sequence(&consumer);
}

TEST_P(LinearStateWindowTest, DuplicateCheckpointHashesReusePrivateOutputs) {
  auto manager = make_manager();
  Sequence first = make_sequence(0, std::vector<int32_t>(9, 7));
  Sequence second = make_sequence(1, std::vector<int32_t>(9, 7));
  manager->allocate_shared_for_sequence(&first);
  manager->allocate_shared_for_sequence(&second);
  ASSERT_TRUE(manager->allocate_sequence(&first, 4));
  ASSERT_TRUE(manager->allocate_sequence(&second, 4));
  const int32_t second_source_id = second.get_linear_state_slot_id();
  first.kv_state().set_kv_cache_tokens_num(4);
  second.kv_state().set_kv_cache_tokens_num(4);
  ASSERT_TRUE(manager->allocate_sequence(&first, 8));
  ASSERT_TRUE(manager->allocate_sequence(&second, 8));
  EXPECT_EQ(second.get_linear_state_slot_id(), second_source_id);
  EXPECT_EQ(second.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(manager->leaf_of(BlockType::LINEAR)->num_blocks_in_prefix_cache(),
            GetParam() ? 1u : 0u);
  manager->deallocate_for_sequence(&first);
  manager->deallocate_for_sequence(&second);
}

TEST_P(LinearStateWindowTest, PrefixMissStaysMatchedUntilReset) {
  auto manager = make_manager();
  Sequence waiting = make_sequence(0, std::vector<int32_t>(9, 7));
  manager->allocate_shared_for_sequence(&waiting);
  EXPECT_EQ(waiting.kv_cache_tokens_num(), 0u);
  Sequence producer = make_sequence(1, std::vector<int32_t>(9, 7));
  for (const size_t target : {4, 8, 9}) {
    ASSERT_TRUE(manager->allocate_sequence(&producer, target));
    producer.kv_state().set_kv_cache_tokens_num(target);
  }
  manager->deallocate_for_sequence(&producer);
  manager->allocate_shared_for_sequence(&waiting);
  EXPECT_EQ(waiting.kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(manager->allocate_sequence(&waiting, 4));
  EXPECT_EQ(waiting.kv_state().num_blocks(BlockType::LINEAR), 1u);
  manager->deallocate_for_sequence(&waiting);
  waiting.reset();
  manager->allocate_shared_for_sequence(&waiting);
  EXPECT_EQ(waiting.kv_cache_tokens_num(), GetParam() ? 8u : 0u);
  manager->deallocate_for_sequence(&waiting);
}

TEST_P(LinearStateWindowTest, OverlapPrefillKeepsOnlyLiveAndCheckpointBlocks) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const size_t expected_slots = GetParam() ? 2u : 1u;
  const int32_t first_id = sequence.get_linear_state_slot_id();
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 8));
  const int32_t second_id = sequence.get_linear_state_slot_id();
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), expected_slots);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            first_id);
  Batch second_batch(&sequence);
  sequence.kv_state().set_kv_cache_tokens_num(8);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), expected_slots);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), second_id);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 12));
  const int32_t third_id = sequence.get_linear_state_slot_id();
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), expected_slots);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            second_id);
  if (GetParam()) {
    EXPECT_NE(second_id, third_id);
  } else {
    EXPECT_EQ(second_id, third_id);
  }
  Batch third_batch(&sequence);
  sequence.kv_state().set_kv_cache_tokens_num(12);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), expected_slots);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), third_id);
  if (!GetParam()) {
    for (const Block& block : sequence.kv_state().blocks(BlockType::LINEAR)) {
      EXPECT_EQ(block.ref_count(), 1u);
    }
  }
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, PoolReleasesCancelledSequenceBeforeResults) {
  for (const bool discard : {false, true}) {
    KVCacheManager::Options options;
    options.num_blocks(32)
        .block_size(2)
        .enable_linear_state(true)
        .linear_state_chunk_stride(4)
        .linear_state_num_slots(8)
        .enable_prefix_cache(GetParam());
    KVCacheManager pool(options, 1);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
    ASSERT_TRUE(pool.allocate(&sequence, 4));
    std::vector<Batch> first_batch(1);
    first_batch.front().add(&sequence, 4);
    sequence.kv_state().set_kv_cache_tokens_num(4);
    ASSERT_TRUE(pool.allocate(&sequence, 8));
    std::vector<Batch> second_batch(1);
    second_batch.front().add(&sequence, 4);
    sequence.kv_state().set_kv_cache_tokens_num(8);
    sequence.set_cancel();
    if (discard) {
      pool.deallocate_without_cache(&sequence);
    } else {
      pool.deallocate(&sequence);
    }
    EXPECT_FALSE(sequence.has_any_blocks());
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
    EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
    Sequence replacement = make_sequence(1, {9, 9, 9, 9});
    EXPECT_TRUE(pool.allocate(&replacement, 4));
    pool.deallocate_without_cache(&replacement);
  }
}

INSTANTIATE_TEST_SUITE_P(PrefixCacheModes,
                         LinearStateWindowTest,
                         ::testing::Bool());

class SharedKVCacheBlockTest : public ::testing::Test {
 protected:
  BlockManager::Options shared_options(uint32_t num_slots,
                                       bool enable_prefix_cache = false) {
    BlockManager::Options options;
    options.num_blocks(num_slots)
        .block_size(2)
        .enable_linear_state(true)
        .linear_state_chunk_stride(4)
        .linear_state_num_slots(static_cast<int32_t>(num_slots))
        .enable_shared_kv_cache(true)
        .enable_prefix_cache(enable_prefix_cache);
    return options;
  }
};

TEST_F(SharedKVCacheBlockTest, MultimodalPrefixIdentityKeepsBothGroupsAligned) {
  for (const MMType modality : {MMType::IMAGE, MMType::VIDEO}) {
    BlockManager::Options options =
        shared_options(/*num_slots=*/48, /*enable_prefix_cache=*/true);
    options.num_lookahead_tokens(/*value=*/1)
        .num_speculative_tokens(/*value=*/4);
    CompositeBlockManager manager(build_composite_partitions(options), options);
    const auto make_multimodal = [modality](size_t index, uint8_t content_key) {
      MMData mm_data;
      auto& item = mm_data.add(modality);
      item.mutable_state().mutable_token_pos() = {5, 3};
      item.mutable_state().mutable_schedule_data().key.data[0] = content_key;
      return MakeTestSequence(
          index, std::vector<int32_t>(/*count=*/13, /*value=*/7), mm_data);
    };

    Sequence producer = make_multimodal(/*index=*/0, /*content_key=*/1);
    for (const size_t target : {4u, 8u, 12u, 13u}) {
      ASSERT_TRUE(manager.allocate_sequence(&producer, target));
      producer.kv_state().set_kv_cache_tokens_num(target);
    }
    manager.deallocate_for_sequence(&producer);

    Sequence repeated = make_multimodal(/*index=*/1, /*content_key=*/1);
    manager.allocate_shared_for_sequence(&repeated);
    EXPECT_EQ(repeated.kv_cache_tokens_num(), 12u);
    EXPECT_EQ(repeated.kv_state().shared_blocks_num(BlockType::KV), 6u);
    EXPECT_EQ(repeated.kv_state().shared_blocks_num(BlockType::LINEAR), 3u);

    Sequence changed = make_multimodal(/*index=*/2, /*content_key=*/2);
    manager.allocate_shared_for_sequence(&changed);
    // Only the text before the visual span may reuse its Full KV and GDN
    // checkpoint. Equal placeholder token IDs do not identify visual content.
    EXPECT_EQ(changed.kv_cache_tokens_num(), 4u);
    EXPECT_EQ(changed.kv_state().shared_blocks_num(BlockType::KV), 2u);
    EXPECT_EQ(changed.kv_state().shared_blocks_num(BlockType::LINEAR), 1u);
    EXPECT_NE(changed.get_linear_state_slot_id(),
              repeated.get_linear_state_slot_id());

    Sequence text_only =
        MakeTestSequence(/*index=*/3, std::vector<int32_t>(13, 7));
    manager.allocate_shared_for_sequence(&text_only);
    EXPECT_EQ(text_only.kv_cache_tokens_num(), 4u);
    EXPECT_EQ(text_only.kv_state().shared_blocks_num(BlockType::KV), 2u);
    EXPECT_EQ(text_only.kv_state().shared_blocks_num(BlockType::LINEAR), 1u);
    manager.deallocate_for_sequence(&text_only);
    manager.deallocate_for_sequence(&changed);
    manager.deallocate_for_sequence(&repeated);
  }
}

TEST_F(SharedKVCacheBlockTest,
       ExactPrefixHitResumesFromCheckpointBeforePromptEnd) {
  BlockManager::Options options =
      shared_options(/*num_slots=*/48, /*enable_prefix_cache=*/true);
  options.num_lookahead_tokens(/*value=*/1).num_speculative_tokens(/*value=*/4);
  CompositeBlockManager manager(build_composite_partitions(options), options);

  Sequence producer =
      MakeTestSequence(/*index=*/0, std::vector<int32_t>(13, 7));
  int32_t checkpoint_at_eight = -1;
  for (const size_t target : {4u, 8u, 12u, 13u}) {
    ASSERT_TRUE(manager.allocate_sequence(&producer, target));
    producer.kv_state().set_kv_cache_tokens_num(target);
    if (target == 8u) {
      const Slice<Block> linear = producer.kv_state().blocks(BlockType::LINEAR);
      ASSERT_GE(linear.size(), 2u);
      checkpoint_at_eight = linear[1].id();
    }
  }
  manager.deallocate_for_sequence(&producer);

  Sequence repeated =
      MakeTestSequence(/*index=*/1, std::vector<int32_t>(12, 7));
  manager.allocate_shared_for_sequence(&repeated);

  EXPECT_EQ(repeated.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(repeated.kv_state().shared_blocks_num(BlockType::KV), 4u);
  const Slice<Block> repeated_linear =
      repeated.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(repeated_linear.size(), 2u);
  EXPECT_FALSE(repeated_linear[0].is_valid());
  ASSERT_TRUE(repeated_linear[1].is_valid());
  EXPECT_EQ(repeated_linear[1].id(), checkpoint_at_eight);

  manager.deallocate_for_sequence(&repeated);
}

TEST_F(SharedKVCacheBlockTest, FullAndLinearReuseOnePhysicalIdSpace) {
  const BlockManager::Options options = shared_options(/*num_slots=*/5);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/3);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(full.size(), 3u);
  ASSERT_EQ(linear.size(), 1u);
  std::unordered_set<int32_t> ids;
  for (const Block& block : full) {
    EXPECT_GT(block.id(), 0);
    ids.insert(block.id());
  }
  EXPECT_EQ(ids.count(linear[0].id()), 0u);
  EXPECT_EQ(manager.num_total_blocks(), 4u);
  EXPECT_EQ(manager.admission_capacity(), 4u);
  EXPECT_EQ(manager.num_free_blocks(), 0u);
  EXPECT_EQ(manager.num_used_blocks(), 4u);
  EXPECT_TRUE(manager.leaf_of(/*type=*/BlockType::LINEAR)
                  ->allocate(/*num_blocks=*/1)
                  .empty());

  const int32_t released_id = full.back().id();
  full.pop_back();
  std::vector<Block> reused =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(reused.size(), 1u);
  EXPECT_EQ(reused[0].id(), released_id);
  EXPECT_EQ(manager.num_used_blocks(), 4u);
}

TEST_F(SharedKVCacheBlockTest, ShortageDoesNotConsumePartialCapacity) {
  const BlockManager::Options options = shared_options(/*num_slots=*/4);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
  ASSERT_EQ(full.size(), 2u);
  EXPECT_TRUE(manager.leaf_of(/*type=*/BlockType::LINEAR)
                  ->allocate(/*num_blocks=*/2)
                  .empty());
  EXPECT_EQ(manager.num_free_blocks(), 1u);
  EXPECT_EQ(manager.num_used_blocks(), 2u);
  EXPECT_EQ(manager.leaf_of(/*type=*/BlockType::LINEAR)
                ->allocate(/*num_blocks=*/1)
                .size(),
            1u);
}

TEST_F(SharedKVCacheBlockTest, FinalAliasReleaseMakesSlotReusableAcrossGroups) {
  const BlockManager::Options options = shared_options(/*num_slots=*/3);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(full.size(), 1u);
  Block alias = full[0];
  Block::release(std::move(full));
  EXPECT_EQ(manager.num_used_blocks(), 1u);
  EXPECT_EQ(manager.num_free_blocks(), 1u);
  EXPECT_TRUE(manager.leaf_of(/*type=*/BlockType::LINEAR)
                  ->allocate(/*num_blocks=*/2)
                  .empty());
  alias = Block();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  EXPECT_EQ(manager.leaf_of(/*type=*/BlockType::LINEAR)
                ->allocate(/*num_blocks=*/2)
                .size(),
            2u);
}

TEST_F(SharedKVCacheBlockTest, FullAllocationEvictsUnpinnedLinearCheckpoint) {
  const BlockManager::Options options =
      shared_options(/*num_slots=*/5, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/6, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  BlockManager* linear = manager.leaf_of(BlockType::LINEAR);
  std::vector<Block> checkpoint =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(checkpoint.size(), 1u);
  const int32_t checkpoint_id = checkpoint[0].id();
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash = {1};
  checkpoint[0].set_hash_value(hash.data());
  linear->cache(checkpoint);
  linear->deallocate(checkpoint);
  checkpoint.clear();
  EXPECT_EQ(manager.num_used_blocks(), 1u);
  EXPECT_EQ(manager.num_free_blocks(), 2u);
  ASSERT_EQ(linear->num_blocks_in_prefix_cache(), 1u);

  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  const Slice<Block> full = grown.kv_state().blocks(/*type=*/BlockType::KV);
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 0u);
  EXPECT_TRUE(std::any_of(
      full.begin(), full.end(), [checkpoint_id](const Block& block) {
        return block.id() == checkpoint_id;
      }));
}

TEST_F(SharedKVCacheBlockTest, PinnedCheckpointCannotBeReassigned) {
  const BlockManager::Options options =
      shared_options(/*num_slots=*/4, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/4, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  BlockManager* linear = manager.leaf_of(BlockType::LINEAR);
  std::vector<Block> checkpoint =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(checkpoint.size(), 1u);
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash = {2};
  checkpoint[0].set_hash_value(hash.data());
  linear->cache(checkpoint);
  Block restore_source = checkpoint[0];
  linear->deallocate(checkpoint);
  checkpoint.clear();
  EXPECT_FALSE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(manager.num_free_blocks(), 1u);
  restore_source = Block();
  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 0u);
}

TEST_F(SharedKVCacheBlockTest, SequenceShortageRollsBackBothGroups) {
  const BlockManager::Options options = shared_options(/*num_slots=*/3);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2, 3, 4});
  EXPECT_FALSE(manager.allocate_sequence(&sequence, /*num_tokens=*/4));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(manager.num_free_blocks(), 2u);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_F(SharedKVCacheBlockTest, EmbeddingShortagePreservesSharedCheckpoints) {
  const BlockManager::Options options =
      shared_options(/*num_slots=*/4, /*enable_prefix_cache=*/true);
  auto leaves = build_composite_partitions(options);
  auto embedding = std::make_unique<EmbeddingBlockManager>(/*num_blocks=*/1);
  const auto embedding_id = embedding->partition_id();
  leaves.emplace(
      embedding_id,
      CompositeBlockManager::LeafEntry{.leaf = std::move(embedding),
                                       .participates_in_admission = false,
                                       .legacy_type = BlockType::EMBEDDING});
  CompositeBlockManager manager(std::move(leaves), options);
  BlockManager* linear = manager.leaf_of(BlockType::LINEAR);
  std::vector<Block> checkpoint =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(checkpoint.size(), 1u);
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash = {3};
  checkpoint[0].set_hash_value(hash.data());
  linear->cache(checkpoint);
  linear->deallocate(checkpoint);
  checkpoint.clear();

  Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2});
  EXPECT_FALSE(manager.allocate_sequence(&sequence, /*num_tokens=*/2));
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(manager.num_free_blocks(), 2u);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_F(SharedKVCacheBlockTest, SharedPoolsRemainIndependentAcrossDpRanks) {
  KVCacheManager::Options options;
  options.num_blocks(4)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(4)
      .enable_shared_kv_cache(true)
      .enable_prefix_cache(false);
  KVCacheManager pool(options, /*dp_size=*/2);
  Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2, 3, 4});
  sequence.set_dp_rank(0);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/4));
  EXPECT_EQ(pool.num_used_blocks()[0], 3u);
  EXPECT_EQ(pool.num_used_blocks()[1], 0u);
  pool.deallocate_without_cache(&sequence);
  EXPECT_EQ(pool.num_used_blocks()[0], 0u);
}

TEST_F(SharedKVCacheBlockTest, AdmissionReservesTheLiveLinearSlot) {
  KVCacheManager::Options options;
  options.num_blocks(4)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(4)
      .enable_shared_kv_cache(true)
      .enable_prefix_cache(false);
  KVCacheManager pool(options);
  Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2, 3, 4, 5});
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 4}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&sequence, 5}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
}

TEST_F(SharedKVCacheBlockTest, AggregateAdmissionCountsEveryLinearSlot) {
  KVCacheManager::Options options;
  options.num_blocks(6)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(6)
      .enable_shared_kv_cache(true)
      .enable_prefix_cache(false);
  KVCacheManager pool(options);
  Sequence first = MakeTestSequence(/*index=*/0, {1, 2, 3, 4});
  Sequence second = MakeTestSequence(/*index=*/1, {1, 2, 3, 4});
  const std::vector<KVCacheManager::KVCacheReservation> reservations = {
      {&first, 4}, {&second, 4}};
  EXPECT_EQ(pool.check_cache_capacity(reservations,
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
}

TEST_F(SharedKVCacheBlockTest,
       CacheCapacityCheckCountsStateAndRemainingPromptInSharedPool) {
  for (const uint32_t state_slots : {1u, 4u}) {
    SCOPED_TRACE(state_slots);
    KVCacheManager::Options options;
    options.num_blocks(2 * (4 + state_slots))
        .block_size(2)
        .enable_linear_state(true)
        .linear_state_num_slots(options.num_blocks())
        .enable_shared_kv_cache(true)
        .shared_linear_state_slots(state_slots)
        .enable_prefix_cache(false);
    KVCacheManager pool(options);
    Sequence first = MakeTestSequence(0, std::vector<int32_t>(8, 1));
    Sequence second = MakeTestSequence(1, std::vector<int32_t>(8, 2));
    first.set_dp_rank(0);
    second.set_dp_rank(0);
    ASSERT_TRUE(pool.allocate(&first, /*num_tokens=*/2));
    EXPECT_EQ(pool.check_cache_capacity({{&first, 8}},
                                        CacheCapacityCheck::AVAILABLE_CAPACITY),
              CacheCapacityStatus::CAN_ATTEMPT);
    EXPECT_EQ(pool.check_cache_capacity({{&first, 8}, {&second, 8}},
                                        CacheCapacityCheck::AVAILABLE_CAPACITY),
              CacheCapacityStatus::WAIT_FOR_CAPACITY);
    ASSERT_TRUE(pool.allocate(&first, /*num_tokens=*/8));
    EXPECT_FALSE(pool.allocate(&second, /*num_tokens=*/8));
    pool.deallocate_without_cache(&first);
    EXPECT_EQ(pool.check_cache_capacity({{&second, 8}},
                                        CacheCapacityCheck::AVAILABLE_CAPACITY),
              CacheCapacityStatus::CAN_ATTEMPT);
    ASSERT_TRUE(pool.allocate(&second, /*num_tokens=*/8));
    pool.deallocate_without_cache(&second);
  }
}

TEST_F(SharedKVCacheBlockTest, ConcurrentGroupsCannotAllocateTheSameSlot) {
  BlockManager::Options options = shared_options(/*num_slots=*/17);
  options.enable_disagg_pd(true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::promise<void> start;
  std::shared_future<void> ready = start.get_future().share();
  auto full_future = std::async(std::launch::async, [&manager, ready]() {
    ready.wait();
    return manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/8);
  });
  auto linear_future = std::async(std::launch::async, [&manager, ready]() {
    ready.wait();
    return manager.leaf_of(/*type=*/BlockType::LINEAR)
        ->allocate(/*num_blocks=*/8);
  });
  start.set_value();
  std::vector<Block> full = full_future.get();
  std::vector<Block> linear = linear_future.get();
  ASSERT_EQ(full.size(), 8u);
  ASSERT_EQ(linear.size(), 8u);
  std::unordered_set<int32_t> ids;
  for (const Block& block : full) {
    EXPECT_TRUE(ids.insert(block.id()).second);
  }
  for (const Block& block : linear) {
    EXPECT_TRUE(ids.insert(block.id()).second);
  }
  EXPECT_EQ(manager.num_free_blocks(), 0u);
  EXPECT_EQ(manager.num_used_blocks(), 16u);
  full.clear();
  linear.clear();
  EXPECT_EQ(manager.num_free_blocks(), 16u);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_F(SharedKVCacheBlockTest, SlotCostsDetermineUsageAndCrossGroupReuse) {
  BlockManager::Options options = shared_options(/*num_slots=*/15);
  options.shared_linear_state_slots(2);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  EXPECT_EQ(manager.num_total_blocks(), 14u);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(full.size(), 2u);
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_EQ(manager.num_used_blocks(), 4u);
  EXPECT_EQ(manager.num_free_blocks(), 10u);
  EXPECT_EQ(manager.leaf_of(BlockType::KV)->num_used_blocks(), 2u);
  EXPECT_EQ(manager.leaf_of(BlockType::LINEAR)->num_used_blocks(), 2u);

  const int32_t released_id = full.front().id();
  full.front() = Block();
  std::vector<Block> reused =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(reused.size(), 1u);
  EXPECT_EQ(reused.front().id(), released_id);
  EXPECT_EQ(manager.num_used_blocks(), 5u);
  EXPECT_EQ(manager.num_free_blocks(), 9u);
}

TEST_F(SharedKVCacheBlockTest, PaddingSlotIsNeverAllocatedInAnyGroup) {
  BlockManager::Options options = shared_options(/*num_slots=*/15);
  options.shared_linear_state_slots(2);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/7);
  ASSERT_EQ(linear.size(), 7u);
  const std::shared_ptr<StaticKVBlockPool>& pool =
      linear.front().manager()->options().shared_block_pool();
  std::unordered_set<int32_t> slots;
  for (const Block& block : linear) {
    std::vector<int32_t> state_slots;
    pool->append_linear_state_slots(block.id(), state_slots);
    ASSERT_EQ(state_slots.size(), 2u);
    EXPECT_EQ(state_slots.front(), block.id());
    for (const int32_t slot : state_slots) {
      EXPECT_GE(slot, 1);
      EXPECT_TRUE(slots.insert(slot).second);
    }
  }
  EXPECT_EQ(manager.num_free_blocks(), 0u);
  std::vector<int32_t> padding_slots;
  pool->append_linear_state_slots(/*state_id=*/0, padding_slots);
  EXPECT_EQ(padding_slots, std::vector<int32_t>(2, 0));
  linear.clear();
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/14);
  ASSERT_EQ(full.size(), 14u);
  for (const Block& block : full) {
    EXPECT_GE(block.id(), 1);
  }
  EXPECT_EQ(manager.num_free_blocks(), 0u);
}

TEST_F(SharedKVCacheBlockTest, LinearStateTakesNonContiguousGroupSlots) {
  BlockManager::Options options = shared_options(/*num_slots=*/12);
  options.shared_linear_state_slots(2);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/3);
  ASSERT_EQ(full.size(), 3u);
  const int32_t hole = full[1].id();
  full[1] = Block();

  // The released hole and the next free slot need not be adjacent.
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_EQ(linear.front().id(), hole);
  std::vector<int32_t> state_slots;
  linear.front()
      .manager()
      ->options()
      .shared_block_pool()
      ->append_linear_state_slots(linear.front().id(), state_slots);
  ASSERT_EQ(state_slots.size(), 2u);
  EXPECT_EQ(state_slots[0], hole);
  EXPECT_NE(state_slots[1], hole + 1);
  EXPECT_EQ(manager.num_used_blocks(), 4u);
  EXPECT_EQ(manager.num_free_blocks(), 7u);

  // A failed batch leaves every free slot available to the other type.
  EXPECT_TRUE(manager.leaf_of(/*type=*/BlockType::LINEAR)
                  ->allocate(/*num_blocks=*/4)
                  .empty());
  EXPECT_EQ(manager.num_free_blocks(), 7u);
  std::vector<Block> rest =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/7);
  ASSERT_EQ(rest.size(), 7u);
  EXPECT_EQ(manager.num_free_blocks(), 0u);
  rest.clear();
  full.clear();
  linear.clear();
  EXPECT_EQ(manager.num_free_blocks(), 11u);
}

TEST_F(SharedKVCacheBlockTest, CachedStateSlotsServeFullBlocks) {
  BlockManager::Options options =
      shared_options(/*num_slots=*/16, /*enable_prefix_cache=*/true);
  options.shared_linear_state_slots(2);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/20, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  BlockManager* linear_leaf = manager.leaf_of(BlockType::LINEAR);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/5);
  ASSERT_EQ(linear.size(), 5u);
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> first_hash = {4};
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> second_hash = {5};
  linear[1].set_hash_value(first_hash.data());
  linear[3].set_hash_value(second_hash.data());
  linear_leaf->cache(std::vector<Block>{linear[1], linear[3]});
  linear_leaf->deallocate(linear);
  linear.clear();
  ASSERT_EQ(manager.num_free_blocks(), 9u);
  ASSERT_EQ(linear_leaf->num_blocks_in_prefix_cache(), 2u);

  // Retiring one cached state frees both of its group slots.
  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(linear_leaf->num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(manager.num_free_blocks(), 1u);
  EXPECT_EQ(manager.num_used_blocks(), 12u);
}

TEST_F(SharedKVCacheBlockTest, AdmissionCountsSlotsPerBlockType) {
  KVCacheManager::Options options;
  options.num_blocks(17)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(17)
      .enable_shared_kv_cache(true)
      .shared_linear_state_slots(2)
      .enable_prefix_cache(false);
  KVCacheManager pool(options);
  Sequence first = MakeTestSequence(/*index=*/0, {1, 2, 3, 4});
  Sequence second = MakeTestSequence(/*index=*/1, {1, 2, 3, 4});
  EXPECT_EQ(pool.check_cache_capacity({{&first, 28}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&first, 29}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
  EXPECT_EQ(pool.check_cache_capacity({{&first, 12}, {&second, 12}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(pool.check_cache_capacity({{&first, 13}, {&second, 13}},
                                      CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
}

TEST_F(SharedKVCacheBlockTest, ConcurrentGroupSlotsNeverOverlap) {
  BlockManager::Options options = shared_options(/*num_slots=*/43);
  options.enable_disagg_pd(true).shared_linear_state_slots(3);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  std::promise<void> start;
  std::shared_future<void> ready = start.get_future().share();
  auto full_future = std::async(std::launch::async, [&manager, ready]() {
    ready.wait();
    return manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/8);
  });
  auto linear_future = std::async(std::launch::async, [&manager, ready]() {
    ready.wait();
    return manager.leaf_of(/*type=*/BlockType::LINEAR)
        ->allocate(/*num_blocks=*/8);
  });
  start.set_value();
  std::vector<Block> full = full_future.get();
  std::vector<Block> linear = linear_future.get();
  ASSERT_EQ(full.size(), 8u);
  ASSERT_EQ(linear.size(), 8u);
  const std::shared_ptr<StaticKVBlockPool>& pool =
      linear.front().manager()->options().shared_block_pool();
  std::unordered_set<int32_t> slots;
  for (const Block& block : full) {
    EXPECT_GE(block.id(), 1);
    EXPECT_TRUE(slots.insert(block.id()).second);
  }
  for (const Block& block : linear) {
    std::vector<int32_t> state_slots;
    pool->append_linear_state_slots(block.id(), state_slots);
    ASSERT_EQ(state_slots.size(), 3u);
    for (const int32_t slot : state_slots) {
      EXPECT_GE(slot, 1);
      EXPECT_TRUE(slots.insert(slot).second);
    }
  }
  EXPECT_EQ(slots.size(), 32u);
  EXPECT_EQ(manager.num_free_blocks(), 10u);
  EXPECT_EQ(manager.num_used_blocks(), 32u);
  full.clear();
  linear.clear();
  EXPECT_EQ(manager.num_free_blocks(), 42u);
}

class SharedSlabKVCacheBlockTest : public SharedKVCacheBlockTest {
 protected:
  void cache_mtp_branches(CompositeBlockManager& manager,
                          Sequence& first,
                          Sequence& second,
                          std::vector<Block>* linear) {
    const Slice<XXH3Key> first_hashes = first.block_hashes(
        /*block_size=*/2, /*num_lookahead_tokens=*/1);
    const Slice<XXH3Key> second_hashes = second.block_hashes(
        /*block_size=*/2, /*num_lookahead_tokens=*/1);
    first.update_linear_state_hashes(/*chunk_stride=*/4);
    second.update_linear_state_hashes(/*chunk_stride=*/4);
    EXPECT_NE(first_hashes[1], second_hashes[1]);
    EXPECT_EQ(first.linear_state_hashes()[0], second.linear_state_hashes()[0]);
    BlockManager& full_leaf = *manager.leaf_of(BlockType::KV);
    BlockManager& linear_leaf = *manager.leaf_of(BlockType::LINEAR);
    std::vector<Block> first_full =
        manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
    std::vector<Block> second_full =
        manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
    *linear =
        manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
    ASSERT_EQ(first_full.size(), 2u);
    ASSERT_EQ(second_full.size(), 2u);
    ASSERT_EQ(linear->size(), 1u);
    full_leaf.cache(first.tokens(),
                    first_full,
                    /*existed=*/0,
                    first.mm_data(),
                    first_hashes);
    full_leaf.cache(second.tokens(),
                    second_full,
                    /*existed=*/0,
                    second.mm_data(),
                    second_hashes);
    linear->front().set_hash_value(first.linear_state_hashes()[0].data);
    linear_leaf.cache(*linear);
    full_leaf.set_prefix_dependency(first_hashes[1],
                                    first.linear_state_hashes()[0]);
    full_leaf.set_prefix_dependency(second_hashes[1],
                                    second.linear_state_hashes()[0]);
    Block::release(std::move(first_full));
    Block::release(std::move(second_full));
  }

  BlockManager::Options slab_options(size_t num_allocatable_slabs,
                                     bool enable_prefix_cache = false) {
    StaticKVLayoutSpec spec;
    spec.num_slots = 64;
    spec.full_row_bytes = 16;
    spec.conv_row_bytes = 8;
    spec.ssm_row_bytes = 32;
    spec.checkpoint_stride = 2;
    spec.dtype = torch::kFloat32;
    spec.ssm_dtype = torch::kFloat32;
    spec.full_layer_ids = {0, 3};
    spec.linear_layer_ids = {1, 2};
    const StaticKVLayout layout(spec);
    spec.num_slabs = layout.num_reserved_slabs() + num_allocatable_slabs;
    BlockManager::Options options =
        shared_options(/*num_slots=*/64, enable_prefix_cache);
    options.shared_layout(
        std::make_shared<const StaticKVLayout>(std::move(spec)));
    return options;
  }
};

TEST_F(SharedSlabKVCacheBlockTest, ReportsSharedPayloadBytesAndTypedCapacity) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/8);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  EXPECT_EQ(manager.num_total_blocks(), 1024u);
  EXPECT_EQ(manager.admission_capacity(), 1024u);
  EXPECT_EQ(manager.leaf_of(BlockType::KV)->num_free_blocks(), 16u);
  EXPECT_EQ(manager.leaf_of(BlockType::LINEAR)->num_free_blocks(), 7u);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(full.size(), 2u);
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_EQ(full.front().id(), linear.front().id());
  EXPECT_EQ(manager.leaf_of(BlockType::KV)->num_used_blocks(), 128u);
  EXPECT_EQ(manager.leaf_of(BlockType::LINEAR)->num_used_blocks(), 144u);
  EXPECT_EQ(manager.num_used_blocks(), 272u);
  EXPECT_EQ(manager.num_free_blocks(), 752u);
  EXPECT_DOUBLE_EQ(manager.kv_cache_utilization(), 272.0 / 1024.0);
  full.clear();
  linear.clear();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  EXPECT_EQ(manager.num_free_blocks(), 1024u);
}

TEST_F(SharedSlabKVCacheBlockTest,
       ResetDropsSlabAffinityWhileBlocksRemainLeased) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/6);
  for (const bool reset : {false, true}) {
    SCOPED_TRACE(reset);
    CompositeBlockManager manager(build_composite_partitions(options), options);
    BlockManager& full = *manager.leaf_of(BlockType::KV);
    const auto& pool = full.options().shared_block_pool();
    Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2, 3, 4});

    // Fill two KV slabs and pin the first page across a possible reset.
    ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/2));
    KVCacheBlockLease lease(
        {sequence.kv_state().blocks(BlockType::KV).front()});
    auto other = full.allocate(/*num_blocks=*/3);
    ASSERT_EQ(other.size(), 3u);
    const int32_t first_page = pool->final_full_page(other.front().id());
    const int32_t second_page = pool->final_full_page(other.back().id());
    if (reset) {
      manager.deallocate_for_sequence(&sequence);
    }

    // Open a hole in each slab. Growth prefers the first slab, but after a
    // reset the newest free page should win even at the same sequence address.
    other.front() = Block();
    other.pop_back();
    ASSERT_TRUE(manager.allocate_sequence(&sequence, reset ? 2 : 4));
    const auto& block = sequence.kv_state().blocks(BlockType::KV).back();
    EXPECT_EQ(pool->final_full_page(block.id()),
              reset ? second_page : first_page);
    manager.deallocate_for_sequence(&sequence);
  }
}

TEST_F(SharedSlabKVCacheBlockTest,
       StateShortageRollsBackStagedFullAllocations) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/2);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2, 3, 4});
  // Two Full blocks share one group; coupled Conv/SSM needs two more.
  EXPECT_FALSE(manager.allocate_sequence(&sequence, /*num_tokens=*/4));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(manager.num_free_blocks(), 256u);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_EQ(linear.front().id(), 1);
}

TEST_F(SharedSlabKVCacheBlockTest, FailedGrowthPreservesExistingStateMappings) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/3);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(/*index=*/0, {1, 2, 3, 4, 5, 6});
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/2));
  const int32_t full_id = sequence.kv_state().blocks(BlockType::KV)[0].id();
  const int32_t linear_id = sequence.get_linear_state_slot_id();
  const std::shared_ptr<StaticKVBlockPool>& pool =
      manager.leaf_of(BlockType::KV)->options().shared_block_pool();
  std::vector<int32_t> before;
  pool->append_linear_state_slots(linear_id, before);
  EXPECT_FALSE(manager.allocate_sequence(&sequence, /*num_tokens=*/6));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 1u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV)[0].id(), full_id);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), linear_id);
  std::vector<int32_t> after;
  pool->append_linear_state_slots(linear_id, after);
  EXPECT_EQ(after, before);
  EXPECT_EQ(manager.num_used_blocks(), 208u);
  manager.deallocate_for_sequence(&sequence);
  sequence.reset();
  EXPECT_EQ(manager.num_free_blocks(), 384u);
}

TEST_F(SharedSlabKVCacheBlockTest,
       FailedRestoreGrowthCanRetryAndReleaseEverySlab) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/8, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager& full = *manager.leaf_of(BlockType::KV);
  BlockManager& linear = *manager.leaf_of(BlockType::LINEAR);
  const std::shared_ptr<StaticKVBlockPool>& pool =
      full.options().shared_block_pool();
  const size_t initial_free_bytes = manager.num_free_blocks();
  const size_t initial_full_blocks = full.num_free_blocks();
  const size_t initial_linear_blocks = linear.num_free_blocks();
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7};
  Sequence source = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&source, /*num_tokens=*/4));
  source.kv_state().set_kv_cache_tokens_num(4);
  ASSERT_TRUE(manager.allocate_sequence(&source, /*num_tokens=*/6));
  source.kv_state().set_kv_cache_tokens_num(6);
  ASSERT_EQ(linear.num_blocks_in_prefix_cache(), 1u);

  Sequence restored = MakeTestSequence(/*index=*/1, tokens);
  manager.allocate_shared_for_sequence(&restored);
  KVCacheState& state = restored.kv_state();
  ASSERT_EQ(state.kv_cache_tokens_num(), 4u);
  ASSERT_EQ(state.shared_blocks_num(BlockType::KV), 2u);
  ASSERT_EQ(state.shared_blocks_num(BlockType::LINEAR), 1u);
  const int32_t checkpoint_id = restored.get_linear_state_slot_id();
  std::vector<int32_t> full_ids;
  std::vector<int32_t> full_rows;
  full_ids.reserve(state.num_blocks(BlockType::KV));
  for (const Block& block : state.blocks(BlockType::KV)) {
    full_ids.emplace_back(block.id());
    pool->append_full_block_rows(block.id(), &full_rows);
  }
  std::vector<int32_t> checkpoint_rows;
  pool->append_linear_state_slots(checkpoint_id, checkpoint_rows);
  const auto published = state.num_cached_blocks();

  // The source keeps its live state and checkpoint pinned. Full growth fits
  // its remaining KV row, but restoring a shared state needs a private slot.
  const size_t pressure_count = linear.num_free_blocks();
  ASSERT_GT(pressure_count, 0u);
  std::vector<Block> pressure = linear.allocate(pressure_count);
  ASSERT_EQ(pressure.size(), pressure_count);
  ASSERT_GT(full.num_free_blocks(), 0u);
  ASSERT_EQ(linear.num_free_blocks(), 0u);
  const size_t used_bytes = manager.num_used_blocks();
  const size_t free_bytes = manager.num_free_blocks();
  const size_t cached_blocks = manager.num_blocks_in_prefix_cache();
  EXPECT_FALSE(manager.allocate_sequence(&restored, /*num_tokens=*/6));
  ASSERT_EQ(state.num_blocks(BlockType::KV), full_ids.size());
  ASSERT_EQ(state.num_blocks(BlockType::LINEAR), 1u);
  std::vector<int32_t> unchanged_rows;
  for (size_t index = 0; index < full_ids.size(); ++index) {
    EXPECT_EQ(state.blocks(BlockType::KV)[index].id(), full_ids[index]);
    pool->append_full_block_rows(full_ids[index], &unchanged_rows);
  }
  EXPECT_EQ(unchanged_rows, full_rows);
  EXPECT_EQ(restored.get_linear_state_slot_id(), checkpoint_id);
  unchanged_rows.clear();
  pool->append_linear_state_slots(checkpoint_id, unchanged_rows);
  EXPECT_EQ(unchanged_rows, checkpoint_rows);
  EXPECT_EQ(state.num_cached_blocks(), published);
  EXPECT_EQ(state.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(manager.num_used_blocks(), used_bytes);
  EXPECT_EQ(manager.num_free_blocks(), free_bytes);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), cached_blocks);

  Block::release(std::move(pressure));
  ASSERT_TRUE(manager.allocate_sequence(&restored, /*num_tokens=*/6));
  EXPECT_NE(restored.get_linear_state_slot_id(), checkpoint_id);
  EXPECT_EQ(state.blocks(BlockType::LINEAR).front().id(), checkpoint_id);
  state.set_kv_cache_tokens_num(6);
  manager.deallocate_for_sequence(&source);
  manager.deallocate_for_sequence(&restored);
  EXPECT_EQ(manager.num_used_blocks(), 0u);

  Sequence repeated = MakeTestSequence(/*index=*/2, tokens);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(repeated.get_linear_state_slot_id(), checkpoint_id);
  ASSERT_EQ(repeated.kv_state().num_blocks(BlockType::KV), full_ids.size());
  for (size_t index = 0; index < full_ids.size(); ++index) {
    EXPECT_EQ(repeated.kv_state().blocks(BlockType::KV)[index].id(),
              full_ids[index]);
  }
  manager.deallocate_for_sequence(&repeated, /*cache_prefix=*/false);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  const size_t full_cached_blocks = full.num_blocks_in_prefix_cache();
  EXPECT_GT(full_cached_blocks, 0u);
  EXPECT_EQ(full.evict_prefix_cache(full_cached_blocks), full_cached_blocks);
  EXPECT_EQ(linear.evict_prefix_cache(linear.num_blocks_in_prefix_cache()), 1u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  EXPECT_EQ(manager.num_free_blocks(), initial_free_bytes);
  EXPECT_EQ(full.num_free_blocks(), initial_full_blocks);
  EXPECT_EQ(linear.num_free_blocks(), initial_linear_blocks);
}

TEST_F(SharedSlabKVCacheBlockTest,
       FinalAliasKeepsSlabsPinnedAcrossCacheEviction) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/3, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager* linear = manager.leaf_of(BlockType::LINEAR);
  std::vector<Block> checkpoint =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(checkpoint.size(), 1u);
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash = {17};
  checkpoint.front().set_hash_value(hash.data());
  linear->cache(checkpoint);
  Block alias = checkpoint.front();
  linear->deallocate(checkpoint);
  checkpoint.clear();
  EXPECT_EQ(linear->evict_prefix_cache(1), 0u);
  EXPECT_TRUE(manager.leaf_of(/*type=*/BlockType::KV)
                  ->allocate(/*num_blocks=*/6)
                  .empty());
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(manager.num_free_blocks(), 240u);
  alias = Block();
  EXPECT_EQ(linear->evict_prefix_cache(1), 1u);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  EXPECT_EQ(manager.num_free_blocks(), 384u);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/6);
  ASSERT_EQ(full.size(), 6u);
  EXPECT_EQ(manager.num_free_blocks(), 0u);
}

TEST_F(SharedSlabKVCacheBlockTest,
       PrefixRestoreIsBoundedByFullAndLinearCoverage) {
  const std::array<std::pair<size_t, size_t>, 2> cached_counts = {
      std::pair<size_t, size_t>{4, 3}, std::pair<size_t, size_t>{6, 2}};
  for (const auto& [full_count, linear_count] : cached_counts) {
    const BlockManager::Options options = slab_options(
        /*num_allocatable_slabs=*/31, /*enable_prefix_cache=*/true);
    CompositeBlockManager manager(build_composite_partitions(options), options);
    Sequence source =
        MakeTestSequence(/*index=*/0, std::vector<int32_t>(13, 7));
    const Slice<XXH3Key> source_hashes = source.block_hashes(/*block_size=*/2);
    source.update_linear_state_hashes(/*chunk_stride=*/4);
    std::vector<Block> full =
        manager.leaf_of(/*type=*/BlockType::KV)->allocate(full_count);
    std::vector<Block> linear =
        manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(linear_count);
    ASSERT_EQ(full.size(), full_count);
    ASSERT_EQ(linear.size(), linear_count);
    for (size_t index = 0; index < full.size(); ++index) {
      full[index].set_hash_value(source_hashes[index].data);
    }
    for (size_t index = 0; index < linear.size(); ++index) {
      linear[index].set_hash_value(source.linear_state_hashes()[index].data);
    }
    const int32_t checkpoint_at_eight = linear[1].id();
    manager.leaf_of(BlockType::KV)->cache(full);
    manager.leaf_of(BlockType::LINEAR)->cache(linear);
    Block::release(std::move(full));
    Block::release(std::move(linear));
    EXPECT_EQ(manager.num_used_blocks(), 0u);

    Sequence restored =
        MakeTestSequence(/*index=*/1, std::vector<int32_t>(13, 7));
    manager.allocate_shared_for_sequence(&restored);
    EXPECT_EQ(restored.kv_cache_tokens_num(), 8u);
    EXPECT_EQ(restored.kv_state().shared_blocks_num(BlockType::KV), 4u);
    const Slice<Block> state = restored.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(state.size(), 2u);
    EXPECT_FALSE(state.front().is_valid());
    EXPECT_EQ(state.back().id(), checkpoint_at_eight);
    EXPECT_EQ(manager.num_used_blocks(), 4 * 64 + 144);
    manager.deallocate_for_sequence(&restored);
    restored.reset();
  }
}

TEST_F(SharedSlabKVCacheBlockTest,
       PrefixRestoreDeclinesAnImpossibleTransientStateFootprint) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/4, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  ASSERT_TRUE(options.shared_layout()->can_fit(/*full_blocks=*/3,
                                               /*linear_states=*/1));
  ASSERT_FALSE(options.shared_layout()->can_fit(/*full_blocks=*/3,
                                                /*linear_states=*/2));

  Sequence source = MakeTestSequence(/*index=*/0, std::vector<int32_t>(5, 7));
  const Slice<XXH3Key> source_hashes = source.block_hashes(/*block_size=*/2);
  source.update_linear_state_hashes(/*chunk_stride=*/4);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(full.size(), 2u);
  ASSERT_EQ(linear.size(), 1u);
  BlockManager& full_leaf = *manager.leaf_of(BlockType::KV);
  BlockManager& linear_leaf = *manager.leaf_of(BlockType::LINEAR);
  full_leaf.cache(source.tokens(),
                  full,
                  /*existed_shared_blocks_num=*/0,
                  source.mm_data(),
                  source_hashes);
  linear.front().set_hash_value(source.linear_state_hashes()[0].data);
  linear_leaf.cache(linear);
  full_leaf.set_prefix_dependency(source_hashes[1],
                                  source.linear_state_hashes()[0]);
  Block::release(std::move(full));
  Block::release(std::move(linear));
  ASSERT_EQ(full_leaf.num_blocks_in_prefix_cache(), 2u);
  ASSERT_EQ(linear_leaf.num_blocks_in_prefix_cache(), 1u);
  ASSERT_EQ(manager.num_used_blocks(), 0u);

  Sequence sequence = MakeTestSequence(/*index=*/1, std::vector<int32_t>(5, 7));
  manager.allocate_shared_for_sequence(&sequence);
  EXPECT_TRUE(sequence.kv_state().prefix_cache_matched());
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(full_leaf.num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(linear_leaf.num_blocks_in_prefix_cache(), 1u);
  manager.allocate_shared_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(sequence.has_any_blocks());

  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/6));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.kv_state().shared_blocks_num(BlockType::KV), 0u);
  EXPECT_EQ(sequence.kv_state().shared_blocks_num(BlockType::LINEAR), 0u);
  EXPECT_EQ(linear_leaf.num_blocks_in_prefix_cache(), 0u);
  manager.allocate_shared_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  sequence.kv_state().set_kv_cache_tokens_num(5);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 5u);
  manager.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST_F(SharedSlabKVCacheBlockTest,
       FullPressureReclaimsInactiveCheckpointSlabs) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/5, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/12, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  BlockManager* linear = manager.leaf_of(BlockType::LINEAR);
  std::vector<Block> checkpoint =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(checkpoint.size(), 1u);
  const std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash = {23};
  checkpoint.front().set_hash_value(hash.data());
  linear->cache(checkpoint);
  linear->deallocate(checkpoint);
  checkpoint.clear();
  EXPECT_EQ(manager.num_used_blocks(), 144u);
  EXPECT_EQ(manager.num_free_blocks(), 352u);
  ASSERT_EQ(linear->num_blocks_in_prefix_cache(), 1u);
  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(manager.num_free_blocks(), 112u);
  EXPECT_EQ(manager.num_used_blocks(), 528u);
}

TEST_F(SharedSlabKVCacheBlockTest,
       CheckpointPublicationRecordsExactFullBoundary) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/31, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(/*index=*/0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/4));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/8));
  const std::vector<PrefixCacheEntry> checkpoints =
      manager.leaf_of(BlockType::LINEAR)->prefix_cache_entries();
  ASSERT_EQ(checkpoints.size(), 1u);
  EXPECT_EQ(checkpoints.front().hash, sequence.linear_state_hashes()[0]);
  const std::vector<PrefixCacheEntry> full =
      manager.leaf_of(BlockType::KV)->prefix_cache_entries();
  ASSERT_EQ(full.size(), 2u);
  for (const PrefixCacheEntry& entry : full) {
    EXPECT_TRUE(entry.chain_known);
    if (entry.block_index == 1) {
      ASSERT_TRUE(entry.parent.has_value());
      EXPECT_EQ(*entry.parent, sequence.block_hashes(options.block_size())[0]);
      ASSERT_TRUE(entry.dependency.has_value());
      EXPECT_EQ(*entry.dependency, checkpoints.front().hash);
    }
  }
  manager.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST_F(SharedSlabKVCacheBlockTest,
       PressureReclaimsOrphanStateBeforeUsefulFullPrefix) {
  BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/5, /*enable_prefix_cache=*/true);
  options.enable_disagg_pd(true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/2, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  BlockManager& full_leaf = *manager.leaf_of(BlockType::KV);
  BlockManager& linear_leaf = *manager.leaf_of(BlockType::LINEAR);
  Sequence source = MakeTestSequence(/*index=*/0, std::vector<int32_t>(9, 7));
  const Slice<XXH3Key> source_hashes = source.block_hashes(/*block_size=*/2);
  source.update_linear_state_hashes(/*chunk_stride=*/4);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/2);
  ASSERT_EQ(full.size(), 2u);
  ASSERT_EQ(linear.size(), 2u);
  full_leaf.cache(source.tokens(),
                  full,
                  /*existed=*/0,
                  source.mm_data(),
                  source_hashes);
  linear[0].set_hash_value(source.linear_state_hashes()[0].data);
  linear[1].set_hash_value(source.linear_state_hashes()[1].data);
  linear_leaf.cache(linear);
  full_leaf.set_prefix_dependency(source_hashes[1],
                                  source.linear_state_hashes()[0]);
  Block::release(std::move(full));
  Block::release(std::move(linear));

  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(full_leaf.num_blocks_in_prefix_cache(), 2u);
  const std::vector<PrefixCacheEntry> retained =
      linear_leaf.prefix_cache_entries();
  ASSERT_EQ(retained.size(), 1u);
  EXPECT_EQ(retained.front().hash, source.linear_state_hashes()[0]);
}

TEST_F(SharedSlabKVCacheBlockTest,
       PairedEvictionPreservesFullAncestorsUsedByAnotherCheckpoint) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/6, /*enable_prefix_cache=*/true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/2, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  BlockManager& full_leaf = *manager.leaf_of(BlockType::KV);
  BlockManager& linear_leaf = *manager.leaf_of(BlockType::LINEAR);
  Sequence source = MakeTestSequence(/*index=*/0, std::vector<int32_t>(9, 7));
  const Slice<XXH3Key> source_hashes = source.block_hashes(/*block_size=*/2);
  source.update_linear_state_hashes(/*chunk_stride=*/4);
  std::vector<Block> full =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/4);
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/2);
  ASSERT_EQ(full.size(), 4u);
  ASSERT_EQ(linear.size(), 2u);
  full_leaf.cache(source.tokens(),
                  full,
                  /*existed=*/0,
                  source.mm_data(),
                  source_hashes);
  for (size_t index = 0; index < linear.size(); ++index) {
    linear[index].set_hash_value(source.linear_state_hashes()[index].data);
  }
  linear_leaf.cache(linear);
  full_leaf.set_prefix_dependency(source_hashes[1],
                                  source.linear_state_hashes()[0]);
  full_leaf.set_prefix_dependency(source_hashes[3],
                                  source.linear_state_hashes()[1]);
  Block::release(std::move(full));
  Block::release(std::move(linear));

  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(full_leaf.num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(linear_leaf.num_blocks_in_prefix_cache(), 1u);
  Sequence restored = MakeTestSequence(/*index=*/1, std::vector<int32_t>(5, 7));
  manager.allocate_shared_for_sequence(&restored);
  EXPECT_EQ(restored.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(restored.kv_state().shared_blocks_num(BlockType::KV), 2u);
  manager.deallocate_for_sequence(&restored);
  restored.reset();
}

TEST_F(SharedSlabKVCacheBlockTest,
       MtpBranchesSharingOneCheckpointStayInOneDependencyUnit) {
  BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/5, /*enable_prefix_cache=*/true);
  options.num_lookahead_tokens(/*value=*/1);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/4, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  Sequence first = MakeTestSequence(/*index=*/0, {7, 7, 7, 7, 7, 7, 7, 7, 7});
  Sequence second = MakeTestSequence(/*index=*/1, {7, 7, 7, 7, 8, 7, 7, 7, 7});
  std::vector<Block> linear;
  cache_mtp_branches(manager, first, second, &linear);
  ASSERT_EQ(linear.size(), 1u);
  Block::release(std::move(linear));
  ASSERT_EQ(manager.leaf_of(BlockType::KV)->num_blocks_in_prefix_cache(), 3u);
  ASSERT_EQ(manager.leaf_of(BlockType::LINEAR)->num_blocks_in_prefix_cache(),
            1u);
  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(manager.leaf_of(BlockType::KV)->num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(manager.leaf_of(BlockType::LINEAR)->num_blocks_in_prefix_cache(),
            0u);
}

TEST_F(SharedSlabKVCacheBlockTest,
       FullEvictionPreservesPinnedCheckpointWithAlternateMtpEndpoint) {
  BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/6, /*enable_prefix_cache=*/true);
  options.num_lookahead_tokens(/*value=*/1);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence grown = MakeTestSequence(
      /*index=*/42, std::vector<int32_t>(/*count=*/8, /*value=*/9));
  ASSERT_TRUE(manager.allocate_sequence(&grown, /*num_tokens=*/0));
  Sequence first = MakeTestSequence(/*index=*/0, {7, 7, 7, 7, 7, 7, 7, 7, 7});
  Sequence second = MakeTestSequence(/*index=*/1, {7, 7, 7, 7, 8, 7, 7, 7, 7});
  std::vector<Block> pinned;
  cache_mtp_branches(manager, first, second, &pinned);
  ASSERT_EQ(pinned.size(), 1u);
  ASSERT_TRUE(manager.allocate_sequence(&grown, grown.num_tokens()));
  EXPECT_EQ(manager.leaf_of(BlockType::KV)->num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(manager.leaf_of(BlockType::LINEAR)->num_blocks_in_prefix_cache(),
            1u);
  Sequence restored = MakeTestSequence(/*index=*/2, {7, 7, 7, 7, 8});
  manager.allocate_shared_for_sequence(&restored);
  EXPECT_EQ(restored.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(restored.kv_state().shared_blocks_num(BlockType::KV), 2u);
  manager.deallocate_for_sequence(&restored);
  restored.reset();
  Block::release(std::move(pinned));
}

TEST(CompositeBlockManagerTest, V41PrefixCacheKeepsPrefillRolePolicy) {
  const uint32_t window_size = 4 * kBaseBlockSize;
  BlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, window_size, 4);
  opts.grouped_partitions(test::grouped_cache_partitions(
      kBaseBlockSize, window_size, {{1, true}, {2, true}}));

  for (const bool is_decode : {false, true}) {
    SCOPED_TRACE(is_decode);
    opts.instance_is_decode(is_decode);
    CompositeBlockManager manager(build_composite_partitions(opts), opts);
    for (const BlockType type :
         {BlockType::SWA, BlockType::C1, BlockType::C2}) {
      const BlockManager* leaf = manager.leaf_of(type);
      ASSERT_NE(leaf, nullptr);
      EXPECT_EQ(leaf->options().enable_prefix_cache(), !is_decode);
    }
    EXPECT_EQ(manager.prefix_dependencies().empty(), is_decode);
  }
}

TEST(CompositeBlockManagerTest, V4DefaultPrefixCacheKeepsRolePolicy) {
  BlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, 4 * kBaseBlockSize, 4);
  for (const bool is_decode : {false, true}) {
    SCOPED_TRACE(is_decode);
    opts.instance_is_decode(is_decode);
    CompositeBlockManager manager(build_composite_partitions(opts), opts);
    const BlockManager* swa = manager.leaf_of(BlockType::SWA);
    ASSERT_NE(swa, nullptr);
    EXPECT_EQ(swa->options().enable_prefix_cache(), !is_decode);
    for (const BlockType type : {BlockType::C4, BlockType::C128}) {
      const BlockManager* leaf = manager.leaf_of(type);
      ASSERT_NE(leaf, nullptr);
      EXPECT_TRUE(leaf->options().enable_prefix_cache());
    }
  }
}

TEST(CompositeBlockManagerTest,
     SameHistoryStrategyUsesIndependentPartitionIds) {
  const CachePartitionId first{"model-a", 4};
  const CachePartitionId second{"model-a", 9};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(16).enable_prefix_cache(false).grouped_partitions(
      {PagedCachePartition(first, 4, false, components),
       PagedCachePartition(second, 8, false, components)});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  for (const auto& [id, entry] : manager.partition_entries()) {
    EXPECT_FALSE(entry.legacy_type.has_value());
  }
  BlockManager* first_leaf = manager.partition_entries().at(first).leaf.get();
  BlockManager* second_leaf = manager.partition_entries().at(second).leaf.get();
  ASSERT_NE(first_leaf, second_leaf);
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(64, 7));
  ASSERT_TRUE(manager.allocate_sequence(&seq, 9));
  EXPECT_EQ(seq.kv_state().view(first).logical_blocks, 3u);
  EXPECT_EQ(seq.kv_state().view(second).logical_blocks, 2u);
  EXPECT_EQ(seq.kv_state().current_max_tokens_capacity(), 12u);
  EXPECT_FALSE(seq.kv_state().has_multi_block_export());
  const int32_t second_id = seq.kv_state().blocks(second)[0].id();
  ASSERT_TRUE(manager.allocate_sequence(&seq, 17));
  EXPECT_EQ(seq.kv_state().view(first).resident_blocks, 5u);
  EXPECT_EQ(seq.kv_state().view(second).resident_blocks, 3u);
  Block::release(seq.kv_state().take_blocks(first));
  EXPECT_EQ(first_leaf->num_used_blocks(), 0u);
  EXPECT_EQ(second_leaf->num_used_blocks(), 3u);
  EXPECT_EQ(seq.kv_state().blocks(second)[0].id(), second_id);
  manager.deallocate_for_sequence(&seq, false);
  EXPECT_EQ(second_leaf->num_used_blocks(), 0u);
  EXPECT_EQ(first_leaf->num_free_blocks(), 15u);
  EXPECT_EQ(second_leaf->num_free_blocks(), 15u);
}

namespace {

BlockManager::Options history_prefix_options(const CachePartitionId& first,
                                             const CachePartitionId& second,
                                             int32_t second_stride = 4) {
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(true)
      .grouped_partitions({PagedCachePartition(first,
                                               /*token_stride=*/4,
                                               /*enable_prefix_cache=*/true,
                                               components),
                           PagedCachePartition(second,
                                               second_stride,
                                               /*enable_prefix_cache=*/true,
                                               components)});
  return options;
}

}  // namespace

TEST(CompositeBlockManagerTest, IdenticalHashesStayLocalToHistoryPartitions) {
  const CachePartitionId first{"history", 4};
  const CachePartitionId second{"history", 9};
  const auto options = history_prefix_options(first, second);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager& left = *manager.partition_entries().at(first).leaf;
  BlockManager& right = *manager.partition_entries().at(second).leaf;
  // Offset one allocator so a swapped block is observable.
  auto reserved = left.allocate(/*num_blocks=*/1);
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  Sequence source = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&source, /*num_tokens=*/8));
  const int32_t left_id = source.kv_state().blocks(first).front().id();
  const int32_t right_id = source.kv_state().blocks(second).front().id();
  ASSERT_NE(left_id, right_id);
  Block::release(std::move(reserved));
  source.kv_state().set_kv_cache_tokens_num(8);
  manager.deallocate_for_sequence(&source);

  Sequence reader = MakeTestSequence(/*index=*/1, tokens);
  const auto hashes = reader.block_hashes(/*block_size=*/4);
  ASSERT_EQ(hashes.size(), 2u);
  ASSERT_TRUE(left.evict_cached_block(hashes[1]));
  EXPECT_EQ(left.num_blocks_in_prefix_cache(), 1u);
  EXPECT_EQ(right.num_blocks_in_prefix_cache(), 2u);
  manager.allocate_shared_for_sequence(&reader);
  EXPECT_EQ(reader.kv_cache_tokens_num(), 4u);
  ASSERT_EQ(reader.kv_state().shared_blocks_num(first), 1u);
  ASSERT_EQ(reader.kv_state().shared_blocks_num(second), 1u);
  EXPECT_EQ(reader.kv_state().blocks(first).front().id(), left_id);
  EXPECT_EQ(reader.kv_state().blocks(second).front().id(), right_id);
  // The unmatched tail must be evictable while both first blocks are pinned.
  EXPECT_TRUE(right.evict_cached_block(hashes[1]));
  manager.deallocate_for_sequence(&reader, /*cache_prefix=*/false);

  Sequence miss = MakeTestSequence(/*index=*/2, tokens);
  ASSERT_TRUE(right.evict_cached_block(miss.block_hashes(/*block_size=*/4)[0]));
  manager.allocate_shared_for_sequence(&miss);
  EXPECT_EQ(miss.kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(miss.kv_state().has_any_blocks());
  EXPECT_EQ(left.num_used_blocks(), 0u);
  EXPECT_EQ(left.num_blocks_in_prefix_cache(), 1u);
}

TEST(CompositeBlockManagerTest,
     MissingMiddleHistoryInvalidatesLaterCheckpoints) {
  const CachePartitionId first{"history", 4};
  const CachePartitionId second{"history", 9};
  const auto options = history_prefix_options(first, second);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens(13, 7);
  Sequence source = MakeTestSequence(0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&source, 12));
  source.kv_state().set_kv_cache_tokens_num(12);
  manager.deallocate_for_sequence(&source);

  Sequence reader = MakeTestSequence(1, tokens);
  const auto hashes = reader.block_hashes(/*block_size=*/4);
  ASSERT_EQ(hashes.size(), 3u);
  BlockManager& right = *manager.partition_entries().at(second).leaf;
  ASSERT_TRUE(right.evict_cached_block(hashes[1]));
  auto probes = manager.probe_prefix_cache(reader);
  const auto blocks_for = [&](size_t slot) {
    return Slice<Block>(probes[slot].blocks);
  };
  const auto& dependencies = manager.prefix_dependencies();
  EXPECT_FALSE(dependencies.has_checkpoint(12, blocks_for));
  EXPECT_FALSE(dependencies.has_checkpoint(8, blocks_for));
  EXPECT_FALSE(dependencies.has_checkpoint(5, blocks_for));
  EXPECT_TRUE(dependencies.has_checkpoint(4, blocks_for));
  manager.release_probes(probes);
  manager.allocate_shared_for_sequence(&reader);
  EXPECT_EQ(reader.kv_cache_tokens_num(), 4u);
  // The final block was present throughout, beyond the gap.
  EXPECT_TRUE(right.evict_cached_block(hashes[2]));
}

TEST(CompositeBlockManagerTest, CommonHistoryBoundaryKeepsPreallocatedTails) {
  const CachePartitionId fine{"history", 9};
  const CachePartitionId coarse{"history", 4};
  const auto options =
      history_prefix_options(fine, coarse, /*second_stride=*/8);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens(17, 7);
  Sequence reader = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&reader, tokens.size()));
  const KVCacheState& state = reader.kv_state();
  const int32_t fine_tail = state.blocks(fine)[2].id();
  const int32_t coarse_tail = state.blocks(coarse)[1].id();

  Sequence source = MakeTestSequence(/*index=*/1, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&source, /*num_tokens=*/16));
  source.kv_state().set_kv_cache_tokens_num(16);
  manager.deallocate_for_sequence(&source);
  // The fine history can supply 12 tokens, but only 8 of them form a
  // complete coarse block. Both partitions keep private storage past 8.
  BlockManager& leaf = *manager.partition_entries().at(fine).leaf;
  ASSERT_TRUE(
      leaf.evict_cached_block(reader.block_hashes(/*block_size=*/4)[3]));
  manager.allocate_shared_for_sequence(&reader);
  EXPECT_EQ(reader.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(state.shared_blocks_num(fine), 2u);
  EXPECT_EQ(state.shared_blocks_num(coarse), 1u);
  EXPECT_EQ(state.num_cached_blocks(fine), 2u);
  EXPECT_EQ(state.num_cached_blocks(coarse), 1u);
  ASSERT_EQ(state.num_blocks(fine), 5u);
  ASSERT_EQ(state.num_blocks(coarse), 3u);
  EXPECT_EQ(state.blocks(fine)[2].id(), fine_tail);
  EXPECT_EQ(state.blocks(coarse)[1].id(), coarse_tail);
  manager.deallocate_for_sequence(&reader, /*cache_prefix=*/false);
}

TEST(CompositeBlockManagerTest, PendingAliasLimitsTheCommonHistoryPrefix) {
  const CachePartitionId first{"history", 4};
  const CachePartitionId second{"history", 9};
  const auto options = history_prefix_options(first, second);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  BlockManager& right = *manager.partition_entries().at(second).leaf;
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  Sequence seed = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&seed, /*num_tokens=*/8));
  seed.kv_state().set_kv_cache_tokens_num(8);
  manager.deallocate_for_sequence(&seed);

  // Only the second partition needs a new producer for the final block.
  Sequence source = MakeTestSequence(/*index=*/1, tokens);
  const XXH3Key tail = source.block_hashes(/*block_size=*/4)[1];
  ASSERT_TRUE(right.evict_cached_block(tail));
  ASSERT_TRUE(manager.allocate_sequence(&source, /*num_tokens=*/8));
  auto producer = manager.begin_prefix_batch();
  source.kv_state().set_prefix_producer(producer->prefix_producer());
  source.kv_state().set_kv_cache_tokens_num(8);
  manager.publish_prefix(&source);
  producer->submit_forward();
  Sequence independent = MakeTestSequence(/*index=*/2, tokens);
  manager.allocate_shared_for_sequence(&independent);
  EXPECT_EQ(independent.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(independent.kv_state().shared_blocks_num(first), 1u);
  EXPECT_EQ(independent.kv_state().shared_blocks_num(second), 1u);

  auto next = manager.begin_prefix_batch();
  Sequence ordered = MakeTestSequence(/*index=*/3, tokens);
  ordered.kv_state().set_prefix_consumer(next->prefix_producer());
  manager.allocate_shared_for_sequence(&ordered);
  EXPECT_EQ(ordered.kv_cache_tokens_num(), 8u);
  ASSERT_EQ(ordered.kv_state().shared_blocks_num(second), 2u);
  const int32_t pending_id = source.kv_state().blocks(second).back().id();
  EXPECT_EQ(ordered.kv_state().blocks(second).back().id(), pending_id);
  producer->complete_forward();
  Sequence completed = MakeTestSequence(/*index=*/4, tokens);
  manager.allocate_shared_for_sequence(&completed);
  EXPECT_EQ(completed.kv_cache_tokens_num(), 8u);
  ASSERT_EQ(completed.kv_state().shared_blocks_num(second), 2u);
  EXPECT_EQ(completed.kv_state().blocks(second).back().id(), pending_id);
}

TEST(CompositeBlockManagerTest, WindowFallbackRechecksEveryPartition) {
  const CachePartitionId history{"model", 0};
  const CachePartitionId first{"model", 1};
  const CachePartitionId second{"model", 2};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(16)
      .swa_num_blocks(16)
      .swa_blocks_per_seq(1)
      .enable_prefix_cache(true)
      .grouped_partitions(
          {PagedCachePartition(history, 4, true, components),
           PagedCachePartition(first, 4, true, components, 1, 4),
           PagedCachePartition(second, 4, true, components, 1, 4)});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens(13, 17);
  // At 12 tokens only the first window hits. Falling back to 8 satisfies
  // the second window but loses the first. Both are present at 4.
  for (const auto& [id, entry] : manager.partition_entries()) {
    auto blocks = entry.leaf->allocate(3);
    ASSERT_EQ(blocks.size(), 3u);
    if (id != history) {
      const size_t hole = id == first ? 1 : 2;
      entry.leaf->release(std::span<Block>(blocks).subspan(hole, 1));
    }
    entry.leaf->cache(tokens, blocks);
    entry.leaf->release(blocks);
  }
  Sequence reader = MakeTestSequence(0, tokens);
  manager.allocate_shared_for_sequence(&reader);
  EXPECT_EQ(reader.kv_cache_tokens_num(), 4u);
  for (const auto& id : {history, first, second}) {
    ASSERT_EQ(reader.kv_state().shared_blocks_num(id), 1u);
    EXPECT_TRUE(reader.kv_state().blocks(id).front().is_valid());
  }
}

TEST(CompositeBlockManagerTest,
     SameWindowStrategyKeepsIndependentSparseExtents) {
  const CachePartitionId narrow{"window-model", 1};
  const CachePartitionId wide{"window-model", 2};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(64)
      .swa_num_blocks(64)
      .swa_blocks_per_seq(8)
      .enable_prefix_cache(false)
      .grouped_partitions(
          {PagedCachePartition(narrow, 4, false, components, 1, 4),
           PagedCachePartition(wide, 8, false, components, 1, 16)});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(64, 7));
  ASSERT_TRUE(manager.allocate_sequence(&seq, 32));
  seq.kv_state().set_kv_cache_tokens_num(32);
  manager.release_out_of_window_for_sequence(&seq);
  EXPECT_EQ(seq.kv_state().view(narrow).logical_blocks, 8u);
  EXPECT_EQ(seq.kv_state().view(narrow).resident_blocks, 1u);
  EXPECT_EQ(seq.kv_state().view(wide).logical_blocks, 4u);
  EXPECT_TRUE(seq.kv_state().secondary_window_blocks().empty());
  EXPECT_EQ(seq.kv_state().view(wide).resident_blocks, 2u);
  EXPECT_TRUE(seq.kv_state().has_any_blocks());
  ASSERT_TRUE(manager.allocate_sequence(&seq, 48));
  seq.kv_state().set_kv_cache_tokens_num(48);
  manager.release_out_of_window_for_sequence(&seq);
  EXPECT_EQ(seq.kv_state().view(narrow).logical_blocks, 12u);
  EXPECT_EQ(seq.kv_state().view(narrow).resident_blocks, 1u);
  EXPECT_EQ(seq.kv_state().view(wide).logical_blocks, 6u);
  EXPECT_EQ(seq.kv_state().view(wide).resident_blocks, 2u);
  Block::release(seq.kv_state().take_blocks(narrow));
  EXPECT_EQ(manager.partition_entries().at(narrow).leaf->num_used_blocks(), 0u);
  EXPECT_EQ(manager.partition_entries().at(wide).leaf->num_used_blocks(), 2u);
  manager.deallocate_for_sequence(&seq, false);
  EXPECT_EQ(manager.partition_entries().at(wide).leaf->num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest, PartitionShortageReleasesOnlyStagedGrowth) {
  const CachePartitionId coarse{"history", 1};
  const CachePartitionId fine{"history", 2};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(5).enable_prefix_cache(false).grouped_partitions(
      {PagedCachePartition(coarse, 8, false, components),
       PagedCachePartition(fine, 4, false, components)});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(64, 7));
  ASSERT_TRUE(manager.allocate_sequence(&seq, 8));
  const int32_t coarse_id = seq.kv_state().blocks(coarse)[0].id();
  EXPECT_FALSE(manager.allocate_sequence(&seq, 20));
  EXPECT_EQ(seq.kv_state().num_blocks(coarse), 1u);
  EXPECT_EQ(seq.kv_state().num_blocks(fine), 2u);
  EXPECT_EQ(seq.kv_state().blocks(coarse)[0].id(), coarse_id);
  EXPECT_EQ(manager.partition_entries().at(coarse).leaf->num_used_blocks(), 1u);
  EXPECT_EQ(manager.partition_entries().at(coarse).leaf->num_free_blocks(), 3u);
  EXPECT_EQ(manager.partition_entries().at(fine).leaf->num_used_blocks(), 2u);
  ASSERT_TRUE(manager.allocate_sequence(&seq, 16));
  manager.deallocate_for_sequence(&seq, false);
}

TEST(CompositeBlockManagerTest, NewHistoryGeometryNeedsNoWorkerEnum) {
  const CachePartitionId id{"new-history", 7};
  BlockManager::Options options;
  options.num_blocks(128).enable_prefix_cache(false).grouped_partitions(
      {PagedCachePartition(
          id,
          32,
          false,
          {{CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}},
          8)});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  EXPECT_FALSE(manager.partition_entries().at(id).legacy_type.has_value());
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(64, 7));
  ASSERT_TRUE(manager.allocate_sequence(&seq, 33));
  EXPECT_EQ(seq.kv_state().view(id).resident_blocks, 2u);
  EXPECT_EQ(seq.kv_state().current_max_tokens_capacity(), 64u);
  manager.deallocate_for_sequence(&seq, false);
}

TEST(CompositeBlockManagerTest, RecurrentViewKeepsMountedCheckpointBoundary) {
  const CachePartitionId id{"recurrent", 7};
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).partition_id(id).enable_prefix_cache(
      false);
  auto manager = make_linear_manager(std::move(options));
  BlockManager& leaf = *manager.leaf_of(BlockType::LINEAR);
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  KVCacheState& state = seq.kv_state();
  state.bind_partition(id, CacheRetention::RECURRENT, BlockType::LINEAR);
  std::vector<Block> sparse(4);
  sparse.back() = std::move(leaf.allocate(/*num_blocks=*/1).front());
  state.mount_composite_shared(id, std::move(sparse));
  const SequenceCacheView mounted = state.view(id);
  EXPECT_EQ(mounted.logical_blocks, 4u);
  EXPECT_EQ(mounted.resident_blocks, 1u);
  ASSERT_TRUE(mounted.restore_tokens.has_value());
  EXPECT_EQ(*mounted.restore_tokens, 16u);
  const int32_t checkpoint_id = state.blocks(id).back().id();
  ASSERT_TRUE(manager.allocate_sequence(&seq, /*num_tokens=*/20));
  EXPECT_EQ(state.get_linear_block_id(), checkpoint_id);
  EXPECT_EQ(state.view(id).logical_blocks, 1u);
  EXPECT_EQ(state.view(id).restore_tokens, std::optional<size_t>(16));
  EXPECT_EQ(state.get_linear_block_id(), state.blocks(id).back().id());
  state.add_blocks(id, leaf.allocate(/*num_blocks=*/1));
  state.truncate_blocks(id, 1);
  EXPECT_EQ(state.view(id).published_logical_blocks, 4u);
  EXPECT_EQ(state.view(id).restore_tokens, std::optional<size_t>(16));
  state.release_blocks_before(id, 1);
  EXPECT_FALSE(state.view(id).restore_tokens.has_value());
  EXPECT_EQ(state.view(id).logical_blocks, 1u);
  state.reset();
  EXPECT_EQ(leaf.num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest, LegacyBindingMovesHandlesAndForkKeepsIdentity) {
  BlockManager::Options options;
  options.num_blocks(16).block_size(4).enable_prefix_cache(false).partition_id(
      CachePartitionId{"model", 12});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  std::vector<Block> initial =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2);
  seq.kv_state().add_blocks(BlockType::KV, initial);
  initial.clear();
  seq.kv_state().set_num_cached_blocks(BlockType::KV, 1);
  ASSERT_TRUE(manager.allocate_sequence(&seq, 8));
  const CachePartitionId& id = *options.partition_id();
  EXPECT_EQ(seq.kv_state().num_blocks(id), 2u);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(id), 1u);
  KVCacheState fork = seq.kv_state();
  seq.reset();
  EXPECT_EQ(fork.num_blocks(id), 2u);
  EXPECT_EQ(fork.blocks(id)[0].id(), fork.blocks(BlockType::KV)[0].id());
  fork.reset();
  EXPECT_EQ(manager.partition_entries().at(id).leaf->num_free_blocks(), 15u);
}

TEST(CompositeBlockManagerTest, RejectsAmbiguousLegacyTransferForPartitions) {
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(16)
      .enable_prefix_cache(false)
      .enable_disagg_pd(true)
      .grouped_partitions(
          {PagedCachePartition({"model", 1}, 4, false, components),
           PagedCachePartition({"model", 2}, 8, false, components)});
  EXPECT_DEATH(
      {
        CompositeBlockManager manager(build_composite_partitions(options),
                                      options);
      },
      "partition-aware transfer protocols");
}

TEST(CompositeBlockManagerTest, RejectsDuplicateFlatPartitionIdentities) {
  BlockManager::Options options;
  const CachePartitionId id{"model", 7};
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(false)
      .enable_linear_state(true)
      .linear_state_num_slots(8)
      .partition_id(id)
      .linear_partition_id(id);
  EXPECT_DEATH(
      { build_composite_partitions(options); },
      "distinct model-scoped identities");
}

namespace {

const CachePartitionGrowthRequirements& requirements_for(
    const CacheGrowthRequirements& requirements,
    const CachePartitionId& id) {
  const auto it = std::find_if(
      requirements.partitions.begin(),
      requirements.partitions.end(),
      [&id](const auto& partition) { return partition.partition_id == id; });
  CHECK(it != requirements.partitions.end());
  return *it;
}

const CachePartitionCapacity& capacity_for(
    const CacheCapacitySnapshot& snapshot,
    const CachePartitionId& id) {
  const auto it = std::find_if(
      snapshot.partitions.begin(),
      snapshot.partitions.end(),
      [&id](const auto& partition) { return partition.partition_id == id; });
  CHECK(it != snapshot.partitions.end());
  return *it;
}

}  // namespace

TEST(CompositeBlockManagerTest, CacheSnapshotsAreReadOnlyAndRankLocal) {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(true).model_id(
      "snapshot-rank");
  KVCacheManager pool(options, /*dp_size=*/2);
  const KVCacheManager& cache = pool;
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  const CachePartitionId id{"snapshot-rank", 0};
  const auto before = cache.capacity_snapshot(/*dp_rank=*/1);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->partitions.size(), 1u);
  EXPECT_EQ(before->dp_rank, 1);
  EXPECT_EQ(before->partitions[0].blocks.configured_blocks, 7u);
  EXPECT_FALSE(before->shared_pool.has_value());
  const auto initial = cache.cache_growth_requirements(sequence,
                                                       /*num_tokens=*/9,
                                                       /*dp_rank=*/1);
  ASSERT_TRUE(initial.has_value());
  EXPECT_EQ(initial->dp_rank, 1);
  EXPECT_EQ(initial->target_tokens, 9u);
  EXPECT_EQ(requirements_for(*initial, id).growth.additional_blocks, 3u);
  EXPECT_FALSE(sequence.has_any_blocks());
  EXPECT_FALSE(sequence.kv_state().prefix_cache_matched());
  EXPECT_EQ(sequence.dp_rank(), -1);

  sequence.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/5));
  const auto occupied = cache.capacity_snapshot(/*dp_rank=*/1);
  const auto growth = cache.cache_growth_requirements(sequence,
                                                      /*num_tokens=*/9,
                                                      /*dp_rank=*/1);
  ASSERT_TRUE(occupied.has_value());
  ASSERT_TRUE(growth.has_value());
  EXPECT_EQ(requirements_for(*growth, id).current.resident_blocks, 2u);
  EXPECT_EQ(requirements_for(*growth, id).growth.additional_blocks, 1u);
  EXPECT_EQ(occupied->partitions[0].blocks.used_blocks, 2u);
  EXPECT_EQ(occupied->partitions[0].blocks.free_blocks, 5u);
  EXPECT_FALSE(sequence.kv_state().blocks(id).back().is_shared());
  EXPECT_EQ(
      cache.capacity_snapshot(/*dp_rank=*/0)->partitions[0].blocks.free_blocks,
      7u);
  pool.deallocate_without_cache(&sequence);
  EXPECT_EQ(
      cache.capacity_snapshot(/*dp_rank=*/1)->partitions[0].blocks.free_blocks,
      7u);
  // Saved observations own values, never aliases that keep blocks allocated.
  EXPECT_EQ(occupied->partitions[0].blocks.used_blocks, 2u);
  EXPECT_EQ(before->partitions[0].blocks.used_blocks, 0u);
}

TEST(CompositeBlockManagerTest,
     HistoryGrowthCountsPrivateTailAfterPrefixRematch) {
  BlockManager::Options options;
  options.num_blocks(7).block_size(4).enable_prefix_cache(true);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  Sequence producer = MakeTestSequence(/*index=*/0, tokens);
  Sequence consumer = MakeTestSequence(/*index=*/1, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&producer, /*num_tokens=*/12));
  ASSERT_TRUE(manager.allocate_sequence(&consumer, /*num_tokens=*/12));
  const CachePartitionId& id = manager.leaf_of(BlockType::KV)->partition_id();
  const KVCacheState& state = consumer.kv_state();
  const int32_t private_tail = state.blocks(id).back().id();

  producer.kv_state().set_kv_cache_tokens_num(4);
  manager.publish_prefix(&producer);
  manager.allocate_shared_for_sequence(&consumer);
  ASSERT_EQ(state.kv_cache_tokens_num(), 4u);
  producer.kv_state().set_kv_cache_tokens_num(12);
  manager.publish_prefix(&producer);
  manager.allocate_shared_for_sequence(&consumer);
  ASSERT_EQ(state.kv_cache_tokens_num(), 8u);
  ASSERT_EQ(manager.num_free_blocks(), 2u);
  EXPECT_FALSE(manager.allocate_sequence(&consumer, /*num_tokens=*/21));
  ASSERT_EQ(state.num_blocks(id), 3u);
  EXPECT_EQ(state.blocks(id).back().id(), private_tail);
  EXPECT_EQ(manager.num_free_blocks(), 2u);

  // The final prompt block is private for recomputation but already allocated.
  const auto growth = manager.cache_growth_requirements(
      consumer, /*num_tokens=*/17, /*dp_rank=*/0);
  EXPECT_EQ(requirements_for(growth, id).growth.additional_blocks, 2u);
  ASSERT_TRUE(manager.allocate_sequence(&consumer, /*num_tokens=*/17));
  EXPECT_EQ(manager.num_free_blocks(), 0u);
  EXPECT_EQ(state.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(state.shared_blocks_num(id), 2u);
  EXPECT_EQ(state.num_cached_blocks(id), 2u);
  ASSERT_EQ(state.num_blocks(id), 5u);
  EXPECT_EQ(state.blocks(id)[1].id(), producer.kv_state().blocks(id)[1].id());
  EXPECT_EQ(state.blocks(id)[2].id(), private_tail);
  EXPECT_EQ(state.blocks(id)[2].ref_count(), 1u);
  manager.deallocate_for_sequence(&consumer, /*cache_prefix=*/false);
  manager.deallocate_for_sequence(&producer, /*cache_prefix=*/false);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest, CacheSnapshotsPreserveEveryPartitionIdentity) {
  const CachePartitionId fine{"snapshot-model", 4};
  const CachePartitionId coarse{"snapshot-model", 9};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(false)
      .grouped_partitions({PagedCachePartition(coarse, 8, false, components),
                           PagedCachePartition(fine, 4, false, components)});
  KVCacheManager pool(options);
  const KVCacheManager& cache = pool;
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(64, 7));
  const auto initial = cache.cache_growth_requirements(sequence,
                                                       /*num_tokens=*/9,
                                                       /*dp_rank=*/0);
  ASSERT_TRUE(initial.has_value());
  ASSERT_EQ(initial->partitions.size(), 2u);
  EXPECT_EQ(requirements_for(*initial, fine).growth.additional_blocks, 3u);
  EXPECT_EQ(requirements_for(*initial, coarse).growth.additional_blocks, 2u);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/9));
  const auto growth = cache.cache_growth_requirements(sequence,
                                                      /*num_tokens=*/17,
                                                      /*dp_rank=*/0);
  const auto snapshot = cache.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(growth.has_value());
  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(requirements_for(*growth, fine).growth.additional_blocks, 2u);
  EXPECT_EQ(requirements_for(*growth, coarse).growth.additional_blocks, 1u);
  EXPECT_EQ(capacity_for(*snapshot, fine).token_stride, 4u);
  EXPECT_EQ(capacity_for(*snapshot, coarse).token_stride, 8u);
  EXPECT_EQ(capacity_for(*snapshot, fine).blocks.used_blocks, 3u);
  EXPECT_EQ(capacity_for(*snapshot, coarse).blocks.used_blocks, 2u);
  pool.deallocate_without_cache(&sequence);
}

TEST(CompositeBlockManagerTest,
     WindowGrowthRequirementsExcludeSparseRestoreHoles) {
  const CachePartitionId id{"snapshot-window", 3};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  BlockManager::Options options;
  options.num_blocks(64)
      .swa_num_blocks(64)
      .swa_blocks_per_seq(2)
      .enable_prefix_cache(false)
      .instance_is_decode(true)
      .grouped_partitions(
          {PagedCachePartition(id, 4, false, components, 1, 8)});
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  const CacheGrowthRequirements before =
      manager.cache_growth_requirements(sequence,
                                        /*num_tokens=*/32,
                                        /*dp_rank=*/0);
  EXPECT_EQ(requirements_for(before, id).retention, CacheRetention::WINDOW);
  EXPECT_EQ(requirements_for(before, id).growth.additional_blocks, 2u);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/32));
  EXPECT_EQ(sequence.kv_state().view(id).logical_blocks, 8u);
  EXPECT_EQ(sequence.kv_state().view(id).resident_blocks, 2u);
  const CacheGrowthRequirements after =
      manager.cache_growth_requirements(sequence,
                                        /*num_tokens=*/36,
                                        /*dp_rank=*/0);
  EXPECT_EQ(requirements_for(after, id).current.logical_blocks, 8u);
  EXPECT_EQ(requirements_for(after, id).current.resident_blocks, 2u);
  EXPECT_EQ(requirements_for(after, id).growth.additional_blocks, 1u);
  manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
}

TEST(CompositeBlockManagerTest, BoundedReplayKeepsThePartialWindowBlock) {
  const auto options = bounded_replay_options(/*window_size=*/130);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> prompt(769, 7);
  Sequence producer = MakeTestSequence(/*index=*/0, prompt);
  Sequence consumer = MakeTestSequence(/*index=*/1, prompt);

  // An unfinished prefill publishes C1/C2 without its encoder window.
  ASSERT_TRUE(manager.allocate_sequence(&producer, /*num_tokens=*/512));
  producer.kv_state().set_kv_cache_tokens_num(/*num=*/512);
  manager.publish_prefix(&producer);
  manager.allocate_shared_for_sequence(&consumer);
  const KVCacheState& state = consumer.kv_state();
  ASSERT_EQ(state.shared_tokens_num(), 512u);
  ASSERT_EQ(state.swa_replay_start(), std::optional<size_t>(382));
  ASSERT_EQ(state.kv_cache_tokens_num(), 382u);

  const auto& encoder = manager.leaf_of(BlockType::SWA)->partition_id();
  const auto* decoder_slot = options.cache_tables()->decoder_window();
  ASSERT_NE(decoder_slot, nullptr);
  const auto& decoder = decoder_slot->partition_id;
  const auto growth = manager.cache_growth_requirements(
      consumer, /*num_tokens=*/640, /*dp_rank=*/0);
  EXPECT_EQ(requirements_for(growth, encoder).growth.additional_blocks, 3u);
  EXPECT_EQ(requirements_for(growth, decoder).growth.additional_blocks, 3u);

  ASSERT_TRUE(manager.allocate_sequence(&consumer, /*num_tokens=*/640));
  for (const auto& blocks : {state.blocks(encoder), state.blocks(decoder)}) {
    ASSERT_EQ(blocks.size(), 5u);
    EXPECT_FALSE(blocks[0].is_valid());
    EXPECT_FALSE(blocks[1].is_valid());
    EXPECT_TRUE(blocks[2].is_valid());
    EXPECT_TRUE(blocks[3].is_valid());
    EXPECT_TRUE(blocks[4].is_valid());
  }
  EXPECT_EQ(state.kv_cache_tokens_num(), 382u);
  EXPECT_EQ(state.shared_tokens_num(), 512u);
  manager.deallocate_for_sequence(&consumer);
  manager.deallocate_for_sequence(&producer);
}

TEST(CompositeBlockManagerTest,
     RecurrentGrowthRequirementsSeparateOptionalCheckpoint) {
  for (const bool concurrent : {false, true}) {
    BlockManager::Options options;
    options.num_blocks(32)
        .block_size(2)
        .enable_prefix_cache(true)
        .enable_disagg_pd(concurrent)
        .enable_linear_state(true)
        .linear_state_chunk_stride(4)
        .linear_state_num_slots(8);
    CompositeBlockManager manager(build_composite_partitions(options), options);
    const CachePartitionId& id =
        manager.leaf_of(BlockType::LINEAR)->partition_id();
    Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(32, 7));
    const CacheGrowthRequirements initial = manager.cache_growth_requirements(
        sequence, /*num_tokens=*/4, /*dp_rank=*/0);
    EXPECT_EQ(requirements_for(initial, id).growth.additional_blocks, 1u);
    EXPECT_EQ(requirements_for(initial, id).growth.optional_blocks, 0u);
    ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/4));
    sequence.kv_state().set_kv_cache_tokens_num(4);
    const CacheGrowthRequirements checkpoint =
        manager.cache_growth_requirements(
            sequence, /*num_tokens=*/8, /*dp_rank=*/0);
    EXPECT_EQ(requirements_for(checkpoint, id).growth.additional_blocks, 0u);
    EXPECT_EQ(requirements_for(checkpoint, id).growth.optional_blocks, 1u);
    EXPECT_TRUE(sequence.linear_state_hashes().empty());
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(id), 0u);
    // A retained restore source requires a private output before prefill.
    Block retained = sequence.kv_state().blocks(id).back();
    const CacheGrowthRequirements shared = manager.cache_growth_requirements(
        sequence, /*num_tokens=*/8, /*dp_rank=*/0);
    EXPECT_EQ(requirements_for(shared, id).growth.additional_blocks, 1u);
    EXPECT_EQ(requirements_for(shared, id).growth.optional_blocks, 0u);
    retained = Block();
    manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
  }
}

TEST(CompositeBlockManagerTest, CacheSnapshotsIncludeSequenceResources) {
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(false)
      .num_speculative_tokens(2)
      .num_embedding_blocks(3)
      .max_seqs_per_batch(2);
  KVCacheManager pool(options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  const auto requirements = pool.cache_growth_requirements(sequence,
                                                           /*num_tokens=*/16,
                                                           /*dp_rank=*/0);
  const auto capacity = pool.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(requirements.has_value());
  ASSERT_TRUE(capacity.has_value());
  const CachePartitionId& id = legacy_cache_partition_id(BlockType::EMBEDDING);
  EXPECT_EQ(requirements_for(*requirements, id).retention,
            CacheRetention::SEQUENCE);
  EXPECT_EQ(requirements_for(*requirements, id).growth.additional_blocks, 1u);
  EXPECT_FALSE(capacity_for(*capacity, id).participates_in_admission);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
  const auto held = pool.cache_growth_requirements(sequence,
                                                   /*num_tokens=*/20,
                                                   /*dp_rank=*/0);
  ASSERT_TRUE(held.has_value());
  EXPECT_EQ(requirements_for(*held, id).growth.additional_blocks, 0u);
  pool.deallocate_without_cache(&sequence);
}

TEST(CompositeBlockManagerTest, VirtualSnapshotSeparatesLogicalAndLiveBounds) {
  TestVmmKVPageAllocator allocator(/*dp_size=*/2, /*max_pages_per_dp=*/3);
  KVCacheManager::Options options;
  options.num_blocks(8)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(16)
      .model_id("snapshot-virtual");
  KVCacheManager pool(options, /*dp_size=*/2, &allocator);
  const KVCacheManager& cache = pool;
  const auto before = cache.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(before.has_value());
  EXPECT_EQ(before->partitions[0].blocks.configured_blocks, 7u);
  EXPECT_EQ(before->partitions[0].blocks.admission_blocks, 0u);
  ASSERT_TRUE(before->partitions[0].blocks.virtual_pages);
  EXPECT_EQ(before->partitions[0].blocks.virtual_pages->pending_padding_blocks,
            1u);
  Sequence candidate = MakeTestSequence(0, std::vector<int32_t>(8, 1));
  candidate.set_dp_rank(0);
  EXPECT_EQ(cache.check_cache_capacity({{&candidate, 8}},
                                       CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(cache.check_cache_capacity({{&candidate, 8}},
                                       CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  allocator.set_admission_page_limit(/*dp_rank=*/0, 1);
  const auto backed = cache.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(backed.has_value());
  EXPECT_EQ(backed->partitions[0].blocks.configured_blocks, 7u);
  EXPECT_EQ(backed->partitions[0].blocks.admission_blocks, 3u);
  EXPECT_EQ(cache.check_cache_capacity({{&candidate, 16}},
                                       CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::WAIT_FOR_CAPACITY);
  EXPECT_EQ(cache.check_cache_capacity({{&candidate, 8}},
                                       CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(cache.capacity_snapshot(/*dp_rank=*/1)
                ->partitions[0]
                .blocks.admission_blocks,
            0u);
  EXPECT_TRUE(allocator.allocation_requests.empty());

  allocator.set_admission_page_limit(/*dp_rank=*/1, 1);
  pool.reserve_virtual_memory_padding_blocks();
  Sequence producer = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  producer.set_dp_rank(0);
  ASSERT_TRUE(pool.allocate(&producer, /*num_tokens=*/8));
  const auto active = cache.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(active.has_value());
  ASSERT_TRUE(active->partitions[0].blocks.virtual_pages);
  EXPECT_EQ(active->partitions[0].blocks.virtual_pages->mapped_blocks, 3u);
  EXPECT_EQ(active->partitions[0].blocks.virtual_pages->pending_padding_blocks,
            0u);
  EXPECT_EQ(active->partitions[0].blocks.used_blocks, 2u);
  EXPECT_EQ(active->partitions[0].blocks.free_blocks, 1u);
  EXPECT_EQ(active->partitions[0].blocks.admission_blocks, 3u);
  producer.kv_state().set_kv_cache_tokens_num(8);
  pool.publish_prefix(&producer);
  pool.deallocate(&producer);
  const size_t mapping_calls = allocator.allocation_requests.size();
  const auto cached = cache.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(cached.has_value());
  EXPECT_EQ(cached->partitions[0].blocks.used_blocks, 0u);
  EXPECT_EQ(cached->partitions[0].blocks.free_blocks, 1u);
  EXPECT_EQ(cached->partitions[0].blocks.prefix_cached_blocks, 2u);
  EXPECT_EQ(cached->partitions[0].blocks.admission_blocks, 3u);
  EXPECT_EQ(cache.check_cache_capacity({{&candidate, 12}},
                                       CacheCapacityCheck::AVAILABLE_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  EXPECT_EQ(allocator.allocation_requests.size(), mapping_calls);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache()[0], 2u);
}

TEST_F(SharedKVCacheBlockTest, SnapshotSeparatesSharedSlotsFromLogicalHandles) {
  BlockManager::Options options = shared_options(/*num_slots=*/17);
  options.shared_linear_state_slots(3);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/4));
  const CacheCapacitySnapshot snapshot =
      manager.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(snapshot.shared_pool.has_value());
  EXPECT_EQ(snapshot.shared_pool->unit, SharedCacheUnit::SLOTS);
  EXPECT_EQ(snapshot.shared_pool->total_units, 16u);
  EXPECT_EQ(snapshot.shared_pool->used_units, 5u);
  EXPECT_EQ(snapshot.shared_pool->free_units, 11u);
  const CachePartitionCapacity& state = capacity_for(
      snapshot, manager.leaf_of(BlockType::LINEAR)->partition_id());
  EXPECT_EQ(state.blocks.used_blocks, 1u);
  EXPECT_EQ(state.shared_units_per_block, std::optional<size_t>(3));
  EXPECT_EQ(state.blocks.admission_blocks, 5u);
  manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
  EXPECT_EQ(manager.capacity_snapshot(/*dp_rank=*/0).shared_pool->used_units,
            0u);
}

TEST_F(SharedSlabKVCacheBlockTest, SnapshotSeparatesBytesFromLogicalHandles) {
  const BlockManager::Options options =
      slab_options(/*num_allocatable_slabs=*/8);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(32, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/4));
  const CacheCapacitySnapshot snapshot =
      manager.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(snapshot.shared_pool.has_value());
  EXPECT_EQ(snapshot.shared_pool->unit, SharedCacheUnit::BYTES);
  EXPECT_EQ(snapshot.shared_pool->total_units, 1024u);
  EXPECT_EQ(snapshot.shared_pool->used_units, 272u);
  const CachePartitionCapacity& full =
      capacity_for(snapshot, manager.leaf_of(BlockType::KV)->partition_id());
  const CachePartitionCapacity& state = capacity_for(
      snapshot, manager.leaf_of(BlockType::LINEAR)->partition_id());
  EXPECT_EQ(full.blocks.used_blocks, 2u);
  EXPECT_EQ(state.blocks.used_blocks, 1u);
  EXPECT_EQ(full.shared_units_per_block, std::optional<size_t>(64));
  EXPECT_EQ(state.shared_units_per_block, std::optional<size_t>(144));
  EXPECT_EQ(full.blocks.admission_blocks, 16u);
  EXPECT_EQ(state.blocks.admission_blocks, 7u);
  EXPECT_EQ(full.blocks.configured_blocks, 63u);
  EXPECT_EQ(state.blocks.configured_blocks, 63u);
  manager.deallocate_for_sequence(&sequence, /*cache_prefix=*/false);
  EXPECT_EQ(manager.capacity_snapshot(/*dp_rank=*/0).shared_pool->used_units,
            0u);
}

}  // namespace xllm
