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
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "core/util/hash_util.h"
#include "framework/block/grouped_cache_test_utils.h"
#include "tests/core/kv_cache/store_metadata_test_peer.h"

namespace xllm {
namespace {

Sequence make_mtp_sequence(const std::vector<int32_t>& tokens,
                           bool overlap = false) {
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker;
  SequenceParams params;
  params.seq_capacity = tokens.size() + 128;
  params.enable_schedule_overlap = overlap;
  params.sampling_param = &sampling_param;
  params.stopping_checker = &stopping_checker;
  IncrementalDecoder decoder(/*prompt=*/"",
                             tokens.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(/*index=*/0,
                  tokens,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  params);
}

BlockManager::Options mtp_options() {
  BlockManager::Options options;
  options.num_blocks(/*value=*/32)
      .block_size(/*value=*/16)
      .num_lookahead_tokens(/*value=*/1);
  return options;
}

// Replace worker RPCs only; the Sequence, block pools, cache identities, and
// restore/offload decisions under test are real framework objects.
class CacheTransferCoordinator final : public KVTransferCoordinatorBase {
 public:
  void prefetch_from_storage(
      uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) override {
    request_ = std::move(request);
    queries_.insert(queries_.end(),
                    request_->transfer_infos.begin(),
                    request_->transfer_infos.end());
    result_ = std::make_shared<PrefetchResult>(
        /*worker_count=*/1,
        *request_,
        /*batch_size=*/2,
        /*timeout_ms=*/-1,
        std::move(stop_requested),
        std::move(done));
  }
  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      uint64_t /*batch_id*/,
      const std::vector<BlockTransferInfo>& infos) override {
    loads_ = infos;
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(
        folly::makeSemiFuture(static_cast<uint32_t>(infos.size())));
    return results;
  }
  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const std::vector<BlockTransferInfo>& infos) override {
    offloads_ = infos;
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(
        folly::makeSemiFuture(static_cast<uint32_t>(infos.size())));
    return results;
  }
  void finish_prefetch() {
    ASSERT_NE(result_, nullptr);
    for (size_t batch_index = 0; batch_index < request_->batch_count(2);
         ++batch_index) {
      const auto control = result_->record_batch_result(
          /*worker_index=*/0,
          /*gated_hits=*/{1, 1},
          /*non_gated_hits=*/{1, 1});
      ASSERT_TRUE(control.has_value());
      if (*control == PrefetchControl::STOP) {
        break;
      }
    }
    result_->mark_worker_ended(
        /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  }
  const std::vector<BlockTransferInfo>& queries() const { return queries_; }
  const std::vector<BlockTransferInfo>& loads() const { return loads_; }
  const std::vector<BlockTransferInfo>& offloads() const { return offloads_; }

 private:
  std::vector<BlockTransferInfo> queries_;
  std::vector<BlockTransferInfo> loads_;
  std::vector<BlockTransferInfo> offloads_;
  std::shared_ptr<PrefetchResult> result_;
  std::shared_ptr<const StoragePrefetchRequest> request_;
};

KVCacheManager::Options hierarchy_mtp_options() {
  KVCacheManager::Options options;
  options.num_blocks(32)
      .host_num_blocks(64)
      .block_size(16)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(true)
      .num_lookahead_tokens(/*value=*/1);
  return options;
}

KVCacheManager::Options typed_hierarchy_options() {
  KVCacheManager::Options options = hierarchy_mtp_options();
  options.num_blocks(4096)
      .grouped_partitions(test::grouped_cache_partitions(16, 16))
      .swa_num_blocks(256)
      .swa_blocks_per_seq(2)
      .max_tokens_per_batch(4096)
      .max_seqs_per_batch(1)
      .host_num_blocks_by_type(
          {{BlockType::SWA, 512}, {BlockType::C4, 128}, {BlockType::C128, 16}});
  return options;
}

std::shared_ptr<Request> make_mtp_request(const std::vector<int32_t>& tokens) {
  RequestSamplingParam sampling;
  SchedulerParam scheduler;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(16);
  stopping.set_max_context_len(tokens.size() + 16);
  stopping.set_ignore_eos(true);
  RequestState state("mtp-cache-test",
                     tokens,
                     sampling,
                     scheduler,
                     stopping,
                     tokens.size() + 16,
                     /*n=*/1,
                     /*best_of=*/1,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/true,
                     /*enable_schedule_overlap=*/false,
                     /*output_func=*/nullptr,
                     /*outputs_func=*/nullptr);
  return std::make_shared<Request>(
      "request", "x-request", "time", std::move(state), "mtp-cache-test");
}

}  // namespace

TEST(SequenceMtpPrefixCacheTest, OverlapPlaceholdersNeverEnterHashChain) {
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7),
                                        /*overlap=*/true);
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(-1));
  EXPECT_TRUE(sequence
                  .block_hashes(
                      /*block_size=*/16, /*num_lookahead_tokens=*/1)
                  .empty());
  sequence.update_last_step_token(Token(8), /*token_offset=*/0);
  EXPECT_EQ(sequence
                .block_hashes(
                    /*block_size=*/16, /*num_lookahead_tokens=*/1)
                .size(),
            1u);
}

TEST(CompositeMtpPrefixCacheTest, PublishesCompletedKvWithConfirmedLookahead) {
  CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(33, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(15);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);

  sequence.kv_state().set_kv_cache_tokens_num(16);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  Sequence repeated = make_mtp_sequence(tokens);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 16u);
  manager.deallocate_for_sequence(&repeated);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, InBatchBudgetDoesNotPublishUnwrittenKv) {
  CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(33, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  manager.publish_prefix(&sequence, tokens.size());
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);
  sequence.kv_state().set_kv_cache_tokens_num(16);
  manager.publish_prefix(&sequence, tokens.size());
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, RealAppendPublishesEverySafeBlock) {
  for (size_t boundary : {16u, 32u}) {
    for (bool limit_tokens : {false, true}) {
      SCOPED_TRACE(boundary);
      SCOPED_TRACE(limit_tokens);
      CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                    mtp_options());
      std::vector<int32_t> tokens(boundary, 7);
      Sequence sequence = make_mtp_sequence(tokens);
      ASSERT_TRUE(manager.allocate_sequence(&sequence, boundary));
      sequence.kv_state().set_kv_cache_tokens_num(boundary);
      sequence.append_token(Token(8));
      ASSERT_EQ(sequence.kv_cache_tokens_num(), boundary);
      ASSERT_EQ(sequence.hash_tokens(/*num_lookahead_tokens=*/1).size(),
                boundary + 1);
      auto publish = [&]() {
        if (limit_tokens) {
          manager.publish_prefix(&sequence, boundary);
        } else {
          manager.publish_prefix(&sequence);
        }
      };
      publish();
      EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV),
                boundary / 16);
      publish();
      EXPECT_EQ(manager.num_blocks_in_prefix_cache(), boundary / 16);

      tokens.reserve(boundary + 1);
      tokens.emplace_back(8);
      Sequence repeated = make_mtp_sequence(tokens);
      manager.allocate_shared_for_sequence(&repeated);
      EXPECT_EQ(repeated.kv_cache_tokens_num(), boundary);
      manager.deallocate_for_sequence(&repeated);
      tokens.back() = 9;
      Sequence forked = make_mtp_sequence(tokens);
      manager.allocate_shared_for_sequence(&forked);
      EXPECT_EQ(forked.kv_cache_tokens_num(), boundary - 16);
      manager.deallocate_for_sequence(&forked);
      manager.deallocate_for_sequence(&sequence);
    }
  }
}

TEST(CompositeMtpPrefixCacheTest, InBatchBoundsKvBudgetAndCapacitySeparately) {
  for (int32_t constraint : {0, 1, 2}) {
    SCOPED_TRACE(constraint);
    CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                  mtp_options());
    Sequence sequence = make_mtp_sequence(std::vector<int32_t>(33, 7));
    const size_t capacity = constraint == 2 ? 16 : 32;
    ASSERT_TRUE(manager.allocate_sequence(&sequence, capacity));
    sequence.kv_state().set_kv_cache_tokens_num(constraint == 0 ? 15 : 32);
    manager.publish_prefix(&sequence,
                           /*num_tokens=*/constraint == 1 ? 15 : 32);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV),
              constraint == 2 ? 1u : 0u);
    manager.deallocate_for_sequence(&sequence);
  }
}

TEST(CompositeMtpPrefixCacheTest, PublicationPathsShareAnIdempotentCursor) {
  CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(49, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(33);

  // A mid-step publication respects its limit even with more completed KV.
  manager.publish_prefix(&sequence, /*num_tokens=*/17);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 2u);

  // Neither a repeated publication nor the final flush publishes the tail.
  manager.publish_prefix(&sequence, tokens.size());
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 2u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 2u);

  Sequence repeated = make_mtp_sequence(tokens);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 32u);
  manager.deallocate_for_sequence(&repeated);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, FinalFlushKeepsPublishCursorAtSafeBoundary) {
  CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(32, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(32);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, NeverPublishesOverlapPlaceholderIdentity) {
  CompositeBlockManager manager(build_composite_partitions(mtp_options()),
                                mtp_options());
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7),
                                        /*overlap=*/true);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 18));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(-1));
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);

  sequence.update_last_step_token(Token(8), /*token_offset=*/0);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 16u);
  ASSERT_EQ(sequence
                .hash_tokens(
                    /*num_lookahead_tokens=*/1)
                .size(),
            17u);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.deallocate_for_sequence(&sequence);
}

TEST(HierarchyMtpPrefixCacheTest, KeepsCoordinatorAliveForPoolLifetime) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  std::weak_ptr<KVTransferCoordinatorBase> weak_coordinator = coordinator;
  {
    KVCacheManager pool(hierarchy_mtp_options(),
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        coordinator);
    coordinator.reset();
    EXPECT_FALSE(weak_coordinator.expired());
  }
  EXPECT_TRUE(weak_coordinator.expired());
}

TEST(HierarchyMtpPrefixCacheTest, RestoresEveryBlockProvenByStoreHash) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager pool(hierarchy_mtp_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  const std::vector<int32_t> tokens(33, 7);
  auto request = make_mtp_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool request_done = false;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, request);
    request_done = true;
  });
  GlobalKVConnectorTestPeer::drain_lookup(pool);
  ASSERT_EQ(coordinator->queries().size(), 2u);
  EXPECT_FALSE(request_done);
  coordinator->finish_prefetch();
  pool.scheduler_tasks()->run_ready();
  ASSERT_TRUE(request_done);
  pool.allocate_shared(sequence);
  ASSERT_EQ(sequence->kv_cache_tokens_num(), 32u);
  ASSERT_TRUE(pool.allocate(sequence, tokens.size()));
  BatchGroup batches(1);
  batches[0].add(sequence, /*allowed_max_token=*/1);
  pool.transfer_blocks(batches);
  EXPECT_EQ(coordinator->loads().size(), 2u);
  EXPECT_EQ(sequence->kv_state().num_cached_blocks(BlockType::KV), 0u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(sequence->kv_state().num_cached_blocks(BlockType::KV), 2u);
  pool.deallocate(sequence);
  pool.transfer_blocks();
}

TEST(HierarchyMtpPrefixCacheTest, StoreDoesNotQueryWithoutNextToken) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager pool(hierarchy_mtp_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  auto request = make_mtp_request(std::vector<int32_t>(16, 7));
  bool request_done = false;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, request);
    request_done = true;
  });
  EXPECT_TRUE(coordinator->queries().empty());
  GlobalKVConnectorTestPeer::drain_lookup(pool);
  EXPECT_TRUE(request_done);
  pool.deallocate(request->sequences().front().get());
}

TEST(TypedMtpPrefixCacheTest, CompressedCheckpointRequiresNextToken) {
  BlockManager::Options options = mtp_options();
  options.num_blocks(4096)
      .grouped_partitions(test::grouped_cache_partitions(16, 16))
      .swa_num_blocks(256)
      .swa_blocks_per_seq(2)
      .max_tokens_per_batch(4096)
      .max_seqs_per_batch(1)
      .num_speculative_tokens(1);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  const std::vector<int32_t> tokens(2048, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(2048);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C128), 0u);
  sequence.append_token(Token(8));
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 2048u);
  ASSERT_EQ(sequence
                .hash_tokens(
                    /*num_lookahead_tokens=*/1)
                .size(),
            2049u);
  manager.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C128), 1u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C4), 32u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::SWA), 128u);
  std::vector<int32_t> confirmed = tokens;
  confirmed.reserve(tokens.size() + 1);
  confirmed.emplace_back(8);
  Sequence repeated = make_mtp_sequence(confirmed);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 2048u);
  manager.deallocate_for_sequence(&repeated);
  manager.deallocate_for_sequence(&sequence);
}

TEST(TypedMtpPrefixCacheTest, DecodeOffloadWaitsForCompletedLookahead) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager::Options options = typed_hierarchy_options();
  options.instance_is_decode(true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  EXPECT_TRUE(coordinator->offloads().empty());
}

TEST(TypedMtpPrefixCacheTest, DecodeOffloadUsesConfirmedMtpIdentity) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager::Options options = typed_hierarchy_options();
  options.instance_is_decode(true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(8));
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 16u);
  ASSERT_EQ(sequence
                .hash_tokens(
                    /*num_lookahead_tokens=*/1)
                .size(),
            17u);
  const Slice<XXH3Key> hashes = sequence.block_hashes(
      /*block_size=*/16, /*num_lookahead_tokens=*/1);
  ASSERT_EQ(hashes.size(), 1u);
  const XXH3Key expected_hash = hashes[0];
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  ASSERT_EQ(coordinator->offloads().size(), 1u);
  EXPECT_EQ(coordinator->offloads()[0].block_type, BlockType::SWA);
  EXPECT_EQ(XXH3Key(coordinator->offloads()[0].hash_key), expected_hash);
}

TEST(TypedPrefixCacheTest, DecodeOffloadUsesContentIdentityWithoutDeviceStamp) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager::Options options = typed_hierarchy_options();
  options.instance_is_decode(/*value=*/true);
  options.num_lookahead_tokens(/*value=*/0);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  const PrefixHash unstamped_hash{};
  XXH3Key previous_hash(unstamped_hash.data());
  for (int32_t token : {7, 8}) {
    Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, token));
    // Decode receives the completed prefix from prefill rather than probing
    // the grouped device prefix cache locally.
    sequence.kv_state().set_kv_cache_tokens_num(16);
    ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
    sequence.kv_state().set_kv_cache_tokens_num(16);
    // An offload-only device block has no content stamp. Give it a known
    // unrelated value so copying it fails deterministically.
    sequence.kv_state()
        .mutable_blocks(BlockType::SWA)
        ->at(0)
        .set_hash_value(unstamped_hash.data());
    const Slice<int32_t> tokens = sequence.tokens();
    const XXH3Key expected_hash =
        hash_bytes(tokens.data(),
                   tokens.size() * sizeof(int32_t),
                   KVCacheConfig::get_instance().xxh3_128bits_seed());
    EXPECT_NE(expected_hash, previous_hash);
    pool.deallocate(&sequence);
    pool.transfer_blocks();
    ASSERT_EQ(coordinator->offloads().size(), 1u);
    EXPECT_EQ(coordinator->offloads()[0].block_type, BlockType::SWA);
    EXPECT_EQ(XXH3Key(coordinator->offloads()[0].hash_key), expected_hash);
    previous_hash = expected_hash;
  }
}

TEST(HierarchyMtpPrefixCacheTest,
     OffloadPreservesDeviceStampAndCompletedBoundary) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager pool(hierarchy_mtp_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(8));
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 16u);
  ASSERT_EQ(sequence
                .hash_tokens(
                    /*num_lookahead_tokens=*/1)
                .size(),
            17u);
  pool.publish_prefix(&sequence);
  ASSERT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  const XXH3Key device_hash(
      sequence.kv_state().blocks(BlockType::KV)[0].get_immutable_hash_value());
  EXPECT_EQ(
      device_hash,
      sequence.block_hashes(/*block_size=*/16, /*num_lookahead_tokens=*/1)[0]);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  ASSERT_EQ(coordinator->offloads().size(), 1u);
  EXPECT_EQ(coordinator->offloads()[0].block_type, BlockType::KV);
  EXPECT_EQ(XXH3Key(coordinator->offloads()[0].hash_key), device_hash);
}

TEST(HierarchyMtpPrefixCacheTest, HostMatchRejectsDifferentNextToken) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager pool(hierarchy_mtp_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  const std::vector<int32_t> tokens(33, 7);
  auto source = make_mtp_request(tokens);
  bool source_done = false;
  pool.prefetch_from_storage(source, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, source);
    source_done = true;
  });
  GlobalKVConnectorTestPeer::drain_lookup(pool);
  coordinator->finish_prefetch();
  pool.scheduler_tasks()->run_ready();
  ASSERT_TRUE(source_done);
  pool.deallocate(source->sequences().front().get());

  std::vector<int32_t> forked = tokens;
  forked[16] = 8;
  auto first_fork = make_mtp_request(forked);
  Sequence* first = first_fork->sequences().front().get();
  pool.allocate_shared(first);
  EXPECT_EQ(first->kv_cache_tokens_num(), 0u);
  pool.deallocate(first);

  forked = tokens;
  forked[32] = 8;
  auto second_fork = make_mtp_request(forked);
  Sequence* second = second_fork->sequences().front().get();
  pool.allocate_shared(second);
  EXPECT_EQ(second->kv_cache_tokens_num(), 16u);
  pool.deallocate(second);
}

TEST(TypedMtpPrefixCacheTest, StoreQueriesOnlyCompleteDependencyUnits) {
  auto coordinator = std::make_shared<CacheTransferCoordinator>();
  KVCacheManager pool(typed_hierarchy_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  auto exact = make_mtp_request(std::vector<int32_t>(2048, 7));
  bool exact_done = false;
  pool.prefetch_from_storage(exact, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, exact);
    exact_done = true;
  });
  EXPECT_TRUE(coordinator->queries().empty());
  GlobalKVConnectorTestPeer::drain_lookup(pool);
  EXPECT_TRUE(exact_done);
  pool.deallocate(exact->sequences().front().get());

  auto ready = make_mtp_request(std::vector<int32_t>(2049, 7));
  bool ready_done = false;
  pool.prefetch_from_storage(ready, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, ready);
    ready_done = true;
  });
  GlobalKVConnectorTestPeer::drain_lookup(pool);
  // One C128 checkpoint, 32 C4 blocks, and its two-block SWA window.
  ASSERT_EQ(coordinator->queries().size(), 35u);
  EXPECT_FALSE(ready_done);
  coordinator->finish_prefetch();
  pool.scheduler_tasks()->run_ready();
  ASSERT_TRUE(ready_done);
  Sequence* sequence = ready->sequences().front().get();
  pool.allocate_shared(sequence);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 2048u);
  pool.deallocate(sequence);
}

}  // namespace xllm
