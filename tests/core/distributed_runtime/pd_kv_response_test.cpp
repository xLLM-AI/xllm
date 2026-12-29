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

#include "core/disaggregation/pd_kv_response.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/framework/request/sequence_kv_state.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/block/block_manager_impl.h"

namespace xllm {
namespace {

std::vector<uint64_t> group_ids(const proto::KVTransferGroup& group) {
  return {group.ids().begin(), group.ids().end()};
}

TEST(PDKVResponseTest, FlatKVExportsOnlyUnsharedSuffix) {
  KVCacheState state;
  auto* blocks = state.mutable_blocks(BlockType::KV);
  blocks->emplace_back(/*id=*/17, /*allocator=*/nullptr);
  blocks->emplace_back(/*id=*/0, /*allocator=*/nullptr);
  blocks->emplace_back(/*id=*/29, /*allocator=*/nullptr);
  state.set_shared_blocks_num(BlockType::KV, /*num=*/1);
  proto::DisaggResponse response;

  append_pd_kv_transfer_groups(
      state, /*include_linear_state=*/false, &response);

  ASSERT_EQ(response.groups_size(), 1);
  const auto& group = response.groups(0);
  EXPECT_EQ(group.group_id(), cache_group_id(BlockType::KV));
  EXPECT_EQ(group.remote_shared_num(), 1u);
  EXPECT_EQ(group_ids(group), (std::vector<uint64_t>{0, 29}));
  EXPECT_EQ((*blocks)[0].ref_count(), 1u);
}

TEST(PDKVResponseTest, CollectsOnlyUnsharedFlatBlockIdsForVirtualMemory) {
  KVCacheState state;
  auto* blocks = state.mutable_blocks(BlockType::KV);
  blocks->emplace_back(/*id=*/17, /*allocator=*/nullptr);
  blocks->emplace_back(/*id=*/0, /*allocator=*/nullptr);
  blocks->emplace_back(/*id=*/29, /*allocator=*/nullptr);
  state.set_shared_blocks_num(BlockType::KV, /*num=*/1);
  proto::DisaggResponse response;
  std::vector<int32_t> block_ids{91};
  state.mutable_blocks(BlockType::LINEAR)
      ->emplace_back(/*id=*/42, /*allocator=*/nullptr);

  append_pd_kv_transfer_groups(state,
                               /*include_linear_state=*/true,
                               &response,
                               &block_ids);

  ASSERT_EQ(response.groups_size(), 2);
  EXPECT_EQ(block_ids, (std::vector<int32_t>{91, 0, 29}));
  EXPECT_EQ(group_ids(response.groups(0)), (std::vector<uint64_t>{0, 29}));
  EXPECT_EQ(group_ids(response.groups(1)), (std::vector<uint64_t>{42}));
}

TEST(PDKVResponseTest, FlatKVRetainsEmptyGroupForFullySharedPrompt) {
  KVCacheState state;
  state.mutable_blocks(BlockType::KV)
      ->emplace_back(/*id=*/7,
                     /*allocator=*/nullptr);
  state.set_shared_blocks_num(BlockType::KV, /*num=*/1);
  proto::DisaggResponse response;
  std::vector<int32_t> block_ids;

  append_pd_kv_transfer_groups(
      state, /*include_linear_state=*/false, &response, &block_ids);

  EXPECT_TRUE(block_ids.empty());
  ASSERT_EQ(response.groups_size(), 1);
  EXPECT_EQ(response.groups(0).remote_shared_num(), 1u);
  EXPECT_TRUE(response.groups(0).ids().empty());
}

TEST(PDKVResponseTest, GroupedCachesPreserveOrderPrefixesAndSWAGaps) {
  KVCacheState state;
  state.mutable_blocks(BlockType::C128)
      ->emplace_back(/*id=*/128,
                     /*allocator=*/nullptr);
  state.mutable_blocks(BlockType::C4)
      ->emplace_back(/*id=*/4,
                     /*allocator=*/nullptr);
  auto* swa_blocks = state.mutable_blocks(BlockType::SWA);
  swa_blocks->emplace_back();
  swa_blocks->emplace_back(/*id=*/8, /*allocator=*/nullptr);
  state.set_shared_blocks_num(BlockType::C4, /*num=*/1);
  state.mutable_blocks(BlockType::EMBEDDING)
      ->emplace_back(
          /*id=*/99, /*allocator=*/nullptr);
  state.mutable_blocks(BlockType::LINEAR)
      ->emplace_back(/*id=*/42,
                     /*allocator=*/nullptr);
  proto::DisaggResponse response;

  std::vector<int32_t> block_ids;
  append_pd_kv_transfer_groups(
      state, /*include_linear_state=*/true, &response, &block_ids);

  EXPECT_TRUE(block_ids.empty());
  ASSERT_EQ(response.groups_size(), 4);
  EXPECT_EQ(response.groups(0).group_id(), cache_group_id(BlockType::SWA));
  EXPECT_EQ(group_ids(response.groups(0)),
            (std::vector<uint64_t>{std::numeric_limits<uint64_t>::max(), 8}));
  EXPECT_EQ(response.groups(1).group_id(), cache_group_id(BlockType::C4));
  EXPECT_EQ(response.groups(1).remote_shared_num(), 1u);
  EXPECT_EQ(group_ids(response.groups(1)), (std::vector<uint64_t>{4}));
  EXPECT_EQ(response.groups(2).group_id(), cache_group_id(BlockType::C128));
  EXPECT_EQ(group_ids(response.groups(2)), (std::vector<uint64_t>{128}));
  EXPECT_EQ(response.groups(3).group_id(), cache_group_id(BlockType::LINEAR));
  EXPECT_EQ(group_ids(response.groups(3)), (std::vector<uint64_t>{42}));
}

TEST(PDKVResponseTest, IgnoresEmptyGroupedLeavesAndUnrequestedLinearSlot) {
  KVCacheState state;
  state.mutable_blocks(BlockType::SWA);
  state.mutable_blocks(BlockType::LINEAR)
      ->emplace_back(/*id=*/42,
                     /*allocator=*/nullptr);
  proto::DisaggResponse response;

  append_pd_kv_transfer_groups(
      state, /*include_linear_state=*/false, &response);

  ASSERT_EQ(response.groups_size(), 1);
  EXPECT_EQ(response.groups(0).group_id(), cache_group_id(BlockType::KV));
  EXPECT_TRUE(response.groups(0).ids().empty());
}

TEST(PDKVResponseTest,
     BindsReorderedPeerSlotsToLocalPartitionsInBothDirections) {
  BlockManager::Options options;
  options.num_blocks(12).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  KVCacheState decode;
  const CachePartitionId decode_history{"decode", 5};
  const CachePartitionId decode_state{"decode", 0};
  decode.bind_partition(decode_history, CacheRetention::HISTORY, BlockType::KV);
  decode.bind_partition(
      decode_state, CacheRetention::RECURRENT, BlockType::LINEAR);
  decode.add_blocks(decode_history, manager.allocate(2));
  decode.add_blocks(decode_state, manager.allocate(1));
  decode.set_shared_blocks_num(decode_history, 1);
  decode.start_pd_receive(8);

  proto::DisaggResponse response;
  append_pd_kv_transfer_groups(
      decode, /*include_linear_state=*/true, &response);
  ASSERT_EQ(response.groups_size(), 2);
  EXPECT_EQ(response.groups(0).group_id(), 0);
  EXPECT_EQ(response.groups(1).group_id(), 5);
  response.mutable_groups()->SwapElements(0, 1);
  auto* offsets = response.add_virtual_kv_cache_layer_global_offsets();
  offsets->add_k_offsets(1024);
  offsets->add_v_offsets(2048);
  offsets->add_index_offsets(3072);
  proto::DisaggResponse peer;
  ASSERT_TRUE(peer.ParseFromString(response.SerializeAsString()));
  auto destination = decode_pd_push_destination(peer, /*kv_split_size=*/2);
  ASSERT_TRUE(destination);
  EXPECT_TRUE(destination->rank_local_mapping);

  KVCacheState prefill;
  prefill.start_pd_send(std::move(*destination));
  const CachePartitionId history{"prefill", 91};
  const CachePartitionId recurrent{"prefill", 42};
  prefill.bind_partition(history, CacheRetention::HISTORY, BlockType::KV);
  prefill.bind_partition(
      recurrent, CacheRetention::RECURRENT, BlockType::LINEAR);
  prefill.add_blocks(history, manager.allocate(2));
  prefill.add_blocks(recurrent, manager.allocate(2));
  const auto chunk = prefill.prepare_pd_push(8, /*kv_split_size=*/2);
  ASSERT_EQ(chunk.info.mappings.size(), 2u);
  const auto& linear = chunk.info.mappings[0];
  EXPECT_EQ(linear.group_id, 5);
  EXPECT_EQ(linear.local_ids,
            std::vector<uint64_t>{
                static_cast<uint64_t>(prefill.blocks(recurrent).back().id())});
  EXPECT_EQ(linear.remote_ids, group_ids(peer.groups(0)));
  const auto& suffix = chunk.info.mappings[1];
  EXPECT_EQ(suffix.group_id, 0);
  EXPECT_EQ(suffix.local_ids,
            std::vector<uint64_t>{
                static_cast<uint64_t>(prefill.blocks(history).back().id())});
  EXPECT_EQ(suffix.remote_ids, group_ids(peer.groups(1)));
  EXPECT_EQ(chunk.next_block_indices.at(history), 2u);
  ASSERT_EQ(chunk.info.dst_virtual_kv_cache_layer_global_offsets.size(), 1u);
  EXPECT_EQ(chunk.info.dst_virtual_kv_cache_layer_global_offsets.front()
                .index_offsets,
            std::vector<uint64_t>{3072});

  proto::DisaggGenerationsRequest request;
  append_pd_kv_transfer_groups(
      prefill, /*include_linear_state=*/true, &request);
  request.mutable_source_groups()->SwapElements(0, 1);
  proto::DisaggGenerationsRequest received;
  ASSERT_TRUE(received.ParseFromString(request.SerializeAsString()));
  const auto& operation = decode.pd_transfer();
  ASSERT_TRUE(operation->prepare_pull(decode_pd_pull_source(received)));
  const auto& pull = operation->info().mappings;
  ASSERT_EQ(pull.size(), 2u);
  EXPECT_EQ(pull[0].local_ids, linear.remote_ids);
  EXPECT_EQ(pull[0].remote_ids, linear.local_ids);
  EXPECT_EQ(pull[1].local_ids,
            (std::vector<uint64_t>{
                static_cast<uint64_t>(decode.blocks(decode_history)[0].id()),
                static_cast<uint64_t>(decode.blocks(decode_history)[1].id())}));
  EXPECT_EQ(pull[1].remote_ids,
            (std::vector<uint64_t>{
                static_cast<uint64_t>(prefill.blocks(history)[0].id()),
                static_cast<uint64_t>(prefill.blocks(history)[1].id())}));
}

TEST(PDKVResponseTest, RejectsUnknownSlotsAndIncompleteVirtualOffsets) {
  proto::DisaggResponse response;
  auto* group = response.add_groups();
  group->set_group_id(91);
  group->add_ids(17);
  EXPECT_FALSE(decode_pd_push_destination(response, 1));
  group->set_group_id(cache_group_id(BlockType::KV));
  response.add_virtual_kv_cache_layer_global_offsets()->add_k_offsets(256);
  EXPECT_FALSE(decode_pd_push_destination(response, 1));
}

TEST(PDKVResponseDeathTest, RejectsInvalidNonSWABlocks) {
  KVCacheState state;
  state.mutable_blocks(BlockType::C4)->emplace_back();
  proto::DisaggResponse response;

  EXPECT_DEATH(append_pd_kv_transfer_groups(
                   state, /*include_linear_state=*/false, &response),
               "non-SWA leaf");
}

TEST(PDKVResponseDeathTest, RequiresRequestedLinearStateSlot) {
  KVCacheState state;
  proto::DisaggResponse response;

  EXPECT_DEATH(append_pd_kv_transfer_groups(
                   state, /*include_linear_state=*/true, &response),
               "linear-state slot");
}

}  // namespace
}  // namespace xllm
