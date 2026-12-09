#include "core/kv_cache/prefix/prefix_cache.h"

#include <gtest/gtest.h>

#include <cstring>
#include <latch>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/events/kv_cache_event_journal.h"
#include "core/kv_cache/prefix/block_hasher.h"
#include "core/kv_cache/prefix/linear_state_prefix_cache.h"
#include "util/hash_util.h"

namespace xllm {

TEST(PrefixCacheEventTest, PublishesOnlyAfterProducerCompletes) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl allocator(options);
  auto journal = std::make_shared<KVCacheEventJournal>();
  const auto initial = journal->read("", 0);
  PrefixCache cache(/*block_size=*/4);
  cache.set_event_sink(journal, {"model", 0, "gpu"});
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
  auto blocks = allocator.allocate(/*num_blocks=*/2);
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/1);
  KVCacheBlockLease lease({}, {}, producer);
  cache.insert(
      tokens, blocks, /*existed_shared_blocks_num=*/0, MMData(), {}, producer);
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
  EXPECT_TRUE(cache.match(tokens).empty());
  EXPECT_EQ(cache.match(tokens, {}, MMData(), {}, producer).size(), 2u);
  lease.submit_forward();
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
  lease.complete_forward();
  lease.complete_forward();
  cache.insert(
      tokens, blocks, /*existed_shared_blocks_num=*/0, MMData(), {}, producer);
  const auto events = journal->read(initial["epoch"], 0)["events"];
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0]["token_ids"], nlohmann::json({1, 2, 3, 4}));
  EXPECT_EQ(events[1]["token_ids"], nlohmann::json({5, 6, 7, 8}));
  EXPECT_EQ(events[1]["parent_hash"], events[0]["block_hash"]);
  EXPECT_EQ(cache.match(tokens).size(), 2u);

  allocator.deallocate(blocks);
  blocks.clear();
  EXPECT_EQ(cache.evict(2), 2u);
  lease.complete_forward();
  const auto removed = journal->read(initial["epoch"], 2)["events"];
  ASSERT_EQ(removed.size(), 2u);
  EXPECT_EQ(removed[0]["type"], "removed");
  EXPECT_EQ(removed[1]["type"], "removed");
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
}

TEST(PrefixCacheEventTest, CompletedProducerPublishesLaterInsert) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4);
  BlockManagerImpl allocator(options);
  auto journal = std::make_shared<KVCacheEventJournal>();
  PrefixCache cache(/*block_size=*/4);
  cache.set_event_sink(journal, {"model", 0, "gpu"});
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/1);
  producer->complete();
  auto blocks = allocator.allocate(/*num_blocks=*/1);
  cache.insert(std::vector<int32_t>{1, 2, 3, 4},
               blocks,
               /*existed_shared_blocks_num=*/0,
               MMData(),
               {},
               producer);
  const auto events = journal->read("", 0)["events"];
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0]["token_ids"], nlohmann::json({1, 2, 3, 4}));
}

TEST(PrefixCacheEventTest, AbortedEntryReplacementIgnoresLateCompletion) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl allocator(options);
  auto journal = std::make_shared<KVCacheEventJournal>();
  const auto initial = journal->read("", 0);
  PrefixCache cache(/*block_size=*/4);
  cache.set_event_sink(journal, {"model", 0, "gpu"});
  const std::vector<int32_t> tokens = {1, 2, 3, 4};
  auto first = allocator.allocate(/*num_blocks=*/1);
  auto abandoned = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/1);
  {
    KVCacheBlockLease lease({}, {}, abandoned);
    cache.insert(tokens,
                 first,
                 /*existed_shared_blocks_num=*/0,
                 MMData(),
                 {},
                 abandoned);
    lease.submit_forward();
  }
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
  auto replacement = allocator.allocate(/*num_blocks=*/1);
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/2);
  cache.insert(tokens,
               replacement,
               /*existed_shared_blocks_num=*/0,
               MMData(),
               {},
               producer);
  abandoned->complete();
  EXPECT_TRUE(journal->read(initial["epoch"], 0)["events"].empty());
  producer->complete();
  const auto events = journal->read(initial["epoch"], 0)["events"];
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0]["type"], "stored");
  EXPECT_EQ(cache.match(tokens).front().id(), replacement.front().id());
  EXPECT_TRUE(journal->enabled());
}

TEST(PrefixCacheEventTest, CacheDestructionCancelsPendingPublication) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4);
  BlockManagerImpl allocator(options);
  auto journal = std::make_shared<KVCacheEventJournal>();
  const auto initial = journal->read("", 0);
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/1);
  auto blocks = allocator.allocate(/*num_blocks=*/1);
  {
    PrefixCache cache(/*block_size=*/4);
    cache.set_event_sink(journal, {"model", 0, "gpu"});
    cache.insert(std::vector<int32_t>{1, 2, 3, 4},
                 blocks,
                 /*existed_shared_blocks_num=*/0,
                 MMData(),
                 {},
                 producer);
  }
  producer->complete();
  EXPECT_TRUE(journal->read(initial["epoch"], 0)["events"].empty());
  EXPECT_TRUE(journal->enabled());
}

TEST(PrefixCacheEventTest, HashedCopyWaitsForItsProducer) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl allocator(options);
  auto journal = std::make_shared<KVCacheEventJournal>();
  PrefixCache device(/*block_size=*/4);
  device.set_event_sink(journal, {"model", 0, "gpu"});
  auto source = allocator.allocate(/*num_blocks=*/1);
  device.insert(std::vector<int32_t>{1, 2, 3, 4}, source);
  const auto initial = journal->read("", 0);
  auto destination = allocator.allocate(/*num_blocks=*/1);
  destination.front().set_hash_value(source.front().get_immutable_hash_value());
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/1);
  {
    PrefixCache host(/*block_size=*/4);
    host.set_event_sink(journal, {"model", 0, "cpu"});
    host.insert(destination, producer);
    producer->submit();
    EXPECT_TRUE(
        journal->read(initial["epoch"], initial["cursor"])["events"].empty());
    producer->complete();
    const auto events =
        journal->read(initial["epoch"], initial["cursor"])["events"];
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0]["medium"], "cpu");
    EXPECT_EQ(events[0]["token_ids"], nlohmann::json({1, 2, 3, 4}));
  }
  const auto events =
      journal->read(initial["epoch"], initial["cursor"])["events"];
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[1]["type"], "removed");
  producer->complete();
  EXPECT_EQ(journal->read("", 0)["events"].size(), 1u);
}

TEST(PrefixCacheEventTest, ConcurrentCompletionPreservesStoreBeforeCopy) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl allocator(options);
  for (size_t iteration = 0; iteration < 32; ++iteration) {
    SCOPED_TRACE(iteration);
    auto journal = std::make_shared<KVCacheEventJournal>();
    const auto initial = journal->read("", 0);
    PrefixCache device(/*block_size=*/4);
    PrefixCache host(/*block_size=*/4);
    device.set_event_sink(journal, {"model", 0, "gpu"});
    host.set_event_sink(journal, {"model", 0, "cpu"});
    auto producer = std::make_shared<PrefixCacheProducer>(
        PrefixCacheProducer::new_domain(), /*step=*/1);
    auto source = allocator.allocate(/*num_blocks=*/1);
    device.insert(std::vector<int32_t>{1, 2, 3, 4},
                  source,
                  /*existed_shared_blocks_num=*/0,
                  MMData(),
                  {},
                  producer);
    auto destination = allocator.allocate(/*num_blocks=*/1);
    destination.front().set_hash_value(
        source.front().get_immutable_hash_value());
    std::latch start(1);
    std::thread completion([&]() {
      start.wait();
      producer->complete();
    });
    start.count_down();
    host.insert(destination, producer);
    completion.join();

    const auto events = journal->read(initial["epoch"], 0)["events"];
    ASSERT_TRUE(journal->enabled());
    ASSERT_EQ(events.size(), 2u);
    EXPECT_EQ(events[0]["medium"], "gpu");
    EXPECT_EQ(events[1]["medium"], "cpu");
    EXPECT_EQ(events[1]["token_ids"], nlohmann::json({1, 2, 3, 4}));
  }
}

TEST(PrefixCacheTest, EventsRetainMultimodalHashesAndImageIsolation) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl allocator(options);
  auto journal = std::make_shared<KVCacheEventJournal>();
  PrefixCache cache(/*block_size=*/4);
  cache.set_event_sink(journal, {"vlm", 0, "gpu"});
  const std::vector<int32_t> tokens(8, 7);
  MMData image;
  auto& item = image.add(MMType::IMAGE);
  item.mutable_state().mutable_token_pos() = {0, 1};
  item.mutable_state().mutable_schedule_data().key.data[0] = 1;
  auto blocks = allocator.allocate(/*num_blocks=*/2);
  ASSERT_EQ(cache.insert(tokens, blocks, /*existed=*/0, image), 8u);
  const auto events = journal->read("", 0)["events"];
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(
      events[0]["block_hash"],
      KVCacheEventJournal::encode_hash(blocks[0].get_immutable_hash_value()));
  EXPECT_EQ(events[1]["parent_hash"], events[0]["block_hash"]);
  EXPECT_EQ(cache.match(tokens, {}, image).size(), 2u);
  EXPECT_TRUE(cache.match(tokens).empty());
  item.mutable_state().mutable_schedule_data().key.data[0] = 2;
  EXPECT_TRUE(cache.match(tokens, {}, image).empty());
}

TEST(PrefixCacheProducerTest, ReuseRequiresTheProducerExecutionOrder) {
  for (const bool sparse : {false, true}) {
    SCOPED_TRACE(sparse);
    BlockManager::Options options;
    options.num_blocks(8).block_size(4);
    BlockManagerImpl allocator(options);
    std::unique_ptr<PrefixCache> cache =
        sparse ? std::make_unique<LinearStatePrefixCache>(4)
               : std::make_unique<PrefixCache>(4);
    const uint64_t domain = PrefixCacheProducer::new_domain();
    auto producer = std::make_shared<PrefixCacheProducer>(domain, 1);
    auto later = std::make_shared<PrefixCacheProducer>(domain, 2);
    auto earlier = std::make_shared<PrefixCacheProducer>(domain, 0);
    auto draft = std::make_shared<PrefixCacheProducer>(
        PrefixCacheProducer::new_domain(), 2);
    const std::vector<int32_t> tokens(8, 7);
    auto blocks = allocator.allocate(2);
    cache->insert(tokens, blocks, 0, MMData(), {}, producer);
    EXPECT_TRUE(cache->match(tokens).empty());
    EXPECT_TRUE(cache->match(tokens, {}, MMData(), {}, later).empty());
    EXPECT_EQ(cache->match(tokens, {}, MMData(), {}, producer).size(), 2u);
    producer->submit();
    EXPECT_EQ(cache->match(tokens, {}, MMData(), {}, later).size(), 2u);
    EXPECT_TRUE(cache->match(tokens, {}, MMData(), {}, earlier).empty());
    EXPECT_TRUE(cache->match(tokens, {}, MMData(), {}, draft).empty());
    EXPECT_TRUE(cache->match(tokens).empty());
    producer->complete();
    EXPECT_EQ(cache->match(tokens).size(), 2u);
    EXPECT_EQ(cache->match(tokens, {}, MMData(), {}, draft).size(), 2u);
  }
}

TEST(PrefixCacheProducerTest, AbandonedProducerCannotPoisonRecomputedPrefix) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl allocator(options);
  PrefixCache cache(/*block_size=*/4);
  const std::vector<int32_t> tokens(8, 7);
  auto blocks = allocator.allocate(2);
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), 1);
  auto lease = std::make_shared<KVCacheBlockLease>(
      std::vector<Block>{},
      std::vector<std::shared_ptr<KVCacheBlockLease>>{},
      producer);
  cache.insert(tokens, blocks, 0, MMData(), {}, producer);
  const XXH3Key hash(blocks.back().get_immutable_hash_value());
  EXPECT_FALSE(cache.contains(hash));
  EXPECT_TRUE(cache.contains(hash, producer));
  lease.reset();
  producer->complete();
  EXPECT_TRUE(cache.match(tokens, {}, MMData(), {}, producer).empty());
  auto recomputed = allocator.allocate(2);
  cache.insert(tokens, recomputed);
  const auto matched = cache.match(tokens);
  ASSERT_EQ(matched.size(), 2u);
  EXPECT_EQ(matched.front().id(), recomputed.front().id());
  EXPECT_NE(matched.front().id(), blocks.front().id());
}

TEST(PrefixCacheProducerTest,
     PendingProducerPreventsCacheOnlyBlockReclamation) {
  for (const bool finish : {false, true}) {
    SCOPED_TRACE(finish);
    BlockManager::Options options;
    options.num_blocks(4).block_size(4);
    BlockManagerImpl allocator(options);
    PrefixCache cache(/*block_size=*/4);
    const std::vector<int32_t> tokens(4, 7);
    auto producer = std::make_shared<PrefixCacheProducer>(
        PrefixCacheProducer::new_domain(), 1);
    auto blocks = allocator.allocate(1);
    cache.insert(tokens, blocks, 0, MMData(), {}, producer);
    const XXH3Key hash(blocks.front().get_immutable_hash_value());
    allocator.deallocate(blocks);
    blocks.clear();
    ASSERT_EQ(cache.entries().size(), 1u);
    EXPECT_FALSE(cache.entries().front().evictable);
    EXPECT_FALSE(cache.evict_block(hash));
    EXPECT_EQ(cache.evict(1), 0u);
    if (finish) {
      producer->complete();
    } else {
      producer->abort();
    }
    EXPECT_TRUE(cache.entries().front().evictable);
    EXPECT_EQ(cache.evict(1), 1u);
    EXPECT_TRUE(cache.entries().empty());
  }
}

TEST(PrefixCacheMtpTest, DependencySnapshotsDoNotPinTargetedEviction) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(16);
  BlockManagerImpl allocator(options);
  PrefixCache cache(/*block_size=*/16,
                    /*num_lookahead_tokens=*/1);
  const std::vector<int32_t> tokens(33, 7);
  std::vector<Block> blocks = allocator.allocate(/*num_blocks=*/2);
  ASSERT_EQ(cache.insert(tokens, blocks), 32u);
  const XXH3Key first(blocks[0].get_immutable_hash_value());
  const XXH3Key second(blocks[1].get_immutable_hash_value());
  cache.set_dependency(first, second);
  const std::vector<PrefixCacheEntry> initial = cache.entries();
  ASSERT_EQ(initial.size(), 2u);
  for (const PrefixCacheEntry& entry : initial) {
    EXPECT_TRUE(entry.chain_known);
    EXPECT_FALSE(entry.evictable);
    if (entry.block_index == 1) {
      ASSERT_TRUE(entry.parent.has_value());
      EXPECT_EQ(*entry.parent, first);
    } else {
      EXPECT_FALSE(entry.parent.has_value());
      ASSERT_TRUE(entry.dependency.has_value());
      EXPECT_EQ(*entry.dependency, second);
    }
  }
  allocator.deallocate(blocks);
  Block pinned = blocks.front();
  blocks.clear();
  EXPECT_FALSE(cache.evict_block(first));
  EXPECT_TRUE(cache.evict_block(second));
  EXPECT_EQ(cache.num_blocks(), 1u);
  pinned = Block();
  EXPECT_TRUE(cache.evict_block(first));
  EXPECT_TRUE(cache.entries().empty());
}

TEST(PrefixCacheMtpTest, DifferentLookaheadTokenCannotReuseFirstBlock) {
  constexpr uint32_t kBlockSize = 16;
  constexpr size_t kLookahead = 2;
  BlockManager::Options options;
  options.num_blocks(/*value=*/8).block_size(kBlockSize);
  BlockManagerImpl allocator(options);
  PrefixCache cache(kBlockSize, kLookahead);
  std::vector<int32_t> tokens(kBlockSize + kLookahead, 7);
  auto blocks = allocator.allocate(/*num_blocks=*/1);
  cache.insert(tokens, blocks);
  ASSERT_EQ(cache.match(tokens).size(), 1u);

  tokens.back() = 8;
  EXPECT_TRUE(cache.match(tokens).empty());
}

TEST(PrefixCacheMtpTest, RequiresNextTokenEvenWithPrecomputedHashes) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(16);
  BlockManagerImpl allocator(options);
  PrefixCache cache(/*block_size=*/16,
                    /*num_lookahead_tokens=*/1);
  const std::vector<int32_t> tokens(33, 7);
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(),
                       tokens,
                       /*block_size=*/16,
                       hashes,
                       /*num_lookahead_tokens=*/1);
  auto blocks = allocator.allocate(/*num_blocks=*/2);
  constexpr std::pair<size_t, size_t> kCases[] = {
      {0, 0}, {16, 0}, {17, 1}, {32, 1}, {33, 2}};
  for (const auto& [length, ready_blocks] : kCases) {
    SCOPED_TRACE(length);
    const Slice<int32_t> available(tokens, length);
    EXPECT_EQ(cache.insert(available, blocks, /*existed=*/0, MMData(), hashes),
              ready_blocks * 16);
    EXPECT_EQ(cache.match(available, {}, MMData(), hashes).size(),
              ready_blocks);
  }
}

TEST(PrefixCacheMtpTest, ForkedRequestsNeverMixIncompatibleBlocks) {
  BlockManager::Options options;
  options.num_blocks(16).block_size(16);
  BlockManagerImpl allocator(options);
  PrefixCache cache(/*block_size=*/16,
                    /*num_lookahead_tokens=*/1);
  std::vector<int32_t> tokens_a(33, 7);
  tokens_a[16] = 11;
  auto blocks_a = allocator.allocate(/*num_blocks=*/2);
  ASSERT_EQ(cache.insert(tokens_a, blocks_a), 32u);

  std::vector<int32_t> tokens_b = tokens_a;
  tokens_b[16] = 12;
  auto blocks_b = allocator.allocate(/*num_blocks=*/2);
  ASSERT_EQ(cache.insert(tokens_b, blocks_b), 32u);
  const auto matched = cache.match(tokens_b);
  ASSERT_EQ(matched.size(), 2u);
  EXPECT_EQ(matched[0].id(), blocks_b[0].id());
  EXPECT_EQ(matched[1].id(), blocks_b[1].id());

  tokens_b[32] = 13;
  const auto forked = cache.match(tokens_b);
  ASSERT_EQ(forked.size(), 1u);
  EXPECT_EQ(forked[0].id(), blocks_b[0].id());
}

TEST(PrefixCacheMtpTest, IncludesLookaheadAndMatchesPrecomputedChain) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(16);
  BlockManagerImpl allocator(options);
  PrefixCache cache(/*block_size=*/16,
                    /*num_lookahead_tokens=*/1);
  const std::vector<int32_t> tokens(33, 7);
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(),
                       tokens,
                       /*block_size=*/16,
                       hashes,
                       /*num_lookahead_tokens=*/1);
  ASSERT_EQ(hashes.size(), 2u);
  const XXH3Key expected =
      hash_bytes(tokens.data(),
                 /*size=*/17 * sizeof(int32_t),
                 KVCacheConfig::get_instance().xxh3_128bits_seed());
  EXPECT_EQ(hashes[0], expected);
  auto blocks = allocator.allocate(/*num_blocks=*/2);
  ASSERT_EQ(cache.insert(tokens, blocks), 32u);
  const auto matched = cache.match(tokens, {}, MMData(), hashes);
  ASSERT_EQ(matched.size(), 2u);
  EXPECT_EQ(matched[0].id(), blocks[0].id());
  EXPECT_EQ(matched[1].id(), blocks[1].id());
}

TEST(PrefixCacheMtpTest, ResumedMultimodalMatchKeepsOverlappingContent) {
  MMData mm_data;
  mm_data.add(/*type=*/MMType::IMAGE).mutable_state().mutable_token_pos() = {0,
                                                                             1};
  auto& item = mm_data.add(MMType::IMAGE);
  item.mutable_state().mutable_token_pos() = {16, 1};
  std::memset(item.mutable_state().mutable_schedule_data().key.data,
              1,
              XXH3_128BITS_HASH_VALUE_LEN);
  BlockManager::Options options;
  options.num_blocks(8).block_size(16);
  BlockManagerImpl allocator(options);
  PrefixCache cache(
      /*block_size=*/16,
      /*num_lookahead_tokens=*/1);
  const std::vector<int32_t> tokens(33, 7);
  auto blocks = allocator.allocate(/*num_blocks=*/2);
  ASSERT_EQ(cache.insert(tokens, blocks, /*existed=*/0, mm_data), 32u);
  const auto first =
      cache.match(Slice<int32_t>(tokens, /*size=*/17), {}, mm_data);
  ASSERT_EQ(first.size(), 1u);
  EXPECT_EQ(cache.match(tokens, first, mm_data).size(), 2u);
  item.mutable_state().mutable_schedule_data().key.data[0] = 2;
  EXPECT_TRUE(cache.match(tokens, {}, mm_data).empty());
}

TEST(PrefixCacheTest, InsertOperation) {
  constexpr uint32_t kBlockSize = 4;
  BlockManager::Options options;
  options.num_blocks(/*value=*/5).block_size(kBlockSize);
  BlockManagerImpl allocator(options);
  PrefixCache cache(kBlockSize);
  const std::vector<int32_t> first = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<int32_t> second = {9, 10, 11, 12, 13, 14, 15, 16, 17};

  for (const auto* tokens : {&first, &second}) {
    auto blocks = allocator.allocate(/*num_blocks=*/2);
    cache.insert(*tokens, blocks);
  }
  ASSERT_EQ(cache.num_blocks(), 4u);
  ASSERT_EQ(cache.match(second).size(), 2u);
  ASSERT_EQ(cache.match(first).size(), 2u);

  EXPECT_EQ(cache.evict(/*n_blocks=*/1), 1u);
  EXPECT_EQ(cache.match(second).size(), 1u);
  EXPECT_EQ(cache.match(first).size(), 2u);
  EXPECT_EQ(cache.evict(/*n_blocks=*/1), 1u);
  EXPECT_TRUE(cache.match(second).empty());

  auto matched = cache.match(first);
  ASSERT_EQ(matched.size(), 2u);
  cache.insert(first, matched);
  EXPECT_EQ(cache.num_blocks(), 2u);
}

TEST(PrefixCacheTest, EvictOperation) {
  constexpr uint32_t kBlockSize = 4;
  BlockManager::Options options;
  options.num_blocks(/*value=*/5).block_size(kBlockSize);
  BlockManagerImpl allocator(options);
  PrefixCache cache(kBlockSize);
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};

  EXPECT_EQ(cache.evict(/*n_blocks=*/1), 0u);
  {
    auto blocks = allocator.allocate(/*num_blocks=*/2);
    cache.insert(tokens, blocks);
  }
  EXPECT_EQ(allocator.num_free_blocks(), allocator.num_total_blocks() - 2);
  EXPECT_EQ(cache.evict(/*n_blocks=*/2), 2u);
  EXPECT_EQ(allocator.num_free_blocks(), allocator.num_total_blocks());
  EXPECT_TRUE(cache.match(tokens).empty());
}

// Validates the precompute change: match() must return identical blocks whether
// the chained hash is precomputed (passed in) or computed on the fly. Uses a
// long sequence and both full-hit and partial-hit (after eviction) cases.
TEST(PrefixCacheTest, PrecomputedHashMatchesComputedMatch) {
  const uint32_t block_size = 4;
  const uint32_t n_blocks = 200;
  BlockManager::Options options;
  options.num_blocks(n_blocks + 1).block_size(block_size);
  BlockManagerImpl block_manager(options);
  PrefixCache prefix_cache(block_size);

  const std::vector<int32_t> tokens(n_blocks * block_size, 7);
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(), tokens, block_size, hashes);

  // Populate the cache with all blocks via the on-the-fly compute path. Scope
  // the allocated blocks so only the prefix cache holds a reference afterwards
  // (otherwise the blocks stay `is_shared()` and cannot be evicted below).
  {
    std::vector<Block> blocks = block_manager.allocate(n_blocks);
    prefix_cache.insert(tokens, blocks);
  }

  // Full hit: precomputed and computed paths must agree. Scope the matched
  // results too, so they do not pin the blocks as shared before eviction.
  {
    auto full_computed = prefix_cache.match(tokens);
    auto full_precomputed = prefix_cache.match(tokens, {}, MMData(), hashes);
    ASSERT_EQ(full_computed.size(), n_blocks);
    ASSERT_EQ(full_precomputed.size(), full_computed.size());
    for (size_t i = 0; i < full_computed.size(); ++i) {
      EXPECT_EQ(full_computed[i].id(), full_precomputed[i].id());
    }
  }

  // Partial hit: evict part of the cache (suffix-first under LRU), then both
  // paths must still agree (they early-break at the same first miss regardless
  // of hashing strategy).
  prefix_cache.evict(120);
  auto partial_computed = prefix_cache.match(tokens);
  auto partial_precomputed = prefix_cache.match(tokens, {}, MMData(), hashes);
  EXPECT_LT(partial_computed.size(), n_blocks);
  EXPECT_GT(partial_computed.size(), 0u);
  ASSERT_EQ(partial_precomputed.size(), partial_computed.size());
  for (size_t i = 0; i < partial_computed.size(); ++i) {
    EXPECT_EQ(partial_computed[i].id(), partial_precomputed[i].id());
  }
}

// Validates the precompute change on the insert path: inserting with
// precomputed hashes must populate the cache identically to inserting with
// on-the-fly hashing (same block count, same per-block hash value, same chain).
TEST(PrefixCacheTest, PrecomputedHashInsertMatchesComputedInsert) {
  const uint32_t block_size = 4;
  const uint32_t n_blocks = 50;
  BlockManager::Options options;
  options.num_blocks(2 * n_blocks + 2).block_size(block_size);
  BlockManagerImpl block_manager(options);

  const std::vector<int32_t> tokens(n_blocks * block_size, 7);
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(), tokens, block_size, hashes);

  // Cache A: insert via the on-the-fly compute path.
  PrefixCache cache_compute(block_size);
  std::vector<Block> blocks_a = block_manager.allocate(n_blocks);
  cache_compute.insert(tokens, blocks_a);

  // Cache B: insert via the precomputed path.
  PrefixCache cache_precomputed(block_size);
  std::vector<Block> blocks_b = block_manager.allocate(n_blocks);
  cache_precomputed.insert(tokens, blocks_b, /*existed=*/0, MMData(), hashes);

  EXPECT_EQ(cache_compute.num_blocks(), n_blocks);
  EXPECT_EQ(cache_precomputed.num_blocks(), n_blocks);

  for (size_t i = 0; i < n_blocks; ++i) {
    // Both insert paths must stamp the same hash onto each block ...
    EXPECT_EQ(std::memcmp(blocks_a[i].get_immutable_hash_value(),
                          blocks_b[i].get_immutable_hash_value(),
                          XXH3_128BITS_HASH_VALUE_LEN),
              0);
    // ... and it must equal the independently computed chain.
    EXPECT_EQ(std::memcmp(blocks_b[i].get_immutable_hash_value(),
                          hashes[i].data,
                          XXH3_128BITS_HASH_VALUE_LEN),
              0);
  }

  // A full match against the precomputed-built cache hits every block.
  auto matched = cache_precomputed.match(tokens, {}, MMData(), hashes);
  EXPECT_EQ(matched.size(), n_blocks);
}

}  // namespace xllm
