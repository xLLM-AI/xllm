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

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "core/framework/request/sequence_kv_state.h"
#include "core/kv_cache/block/block.h"

namespace xllm {
namespace {

constexpr auto kFlatBlockType = BlockType::KV;
constexpr auto kLinearBlockType = BlockType::LINEAR;
constexpr size_t kLinearSlotCount = 1;

proto::KVTransferGroup& add_transfer_group(
    google::protobuf::RepeatedPtrField<proto::KVTransferGroup>& groups,
    BlockType block_type,
    size_t count) {
  auto& group = *groups.Add();
  group.set_group_id(cache_group_id(block_type));
  group.mutable_ids()->Reserve(static_cast<int32_t>(count));
  return group;
}

}  // namespace

void append_pd_kv_transfer_groups(
    const KVCacheState& kv_state,
    bool include_linear_state,
    proto::DisaggResponse* response,
    std::vector<int32_t>* virtual_memory_block_ids) {
  int32_t linear_id = -1;
  if (include_linear_state) {
    linear_id = kv_state.get_linear_block_id();
    CHECK_GE(linear_id, 0) << "Decode did not allocate a linear-state slot.";
  }

  auto& groups = *response->mutable_groups();
  if (kv_state.has_multi_block_export()) {
    for (const BlockType block_type : kMultiBlockExportOrder) {
      const auto blocks = kv_state.blocks(block_type);
      if (blocks.empty()) {
        continue;
      }
      auto& group = add_transfer_group(groups, block_type, blocks.size());
      group.set_remote_shared_num(
          static_cast<uint32_t>(kv_state.shared_blocks_num(block_type)));
      for (const auto& block : blocks) {
        const bool valid = block.is_valid();
        CHECK(valid || block_type == BlockType::SWA)
            << "Decode allocated an invalid grouped KV block under a "
            << "non-SWA leaf, group_id=" << group.group_id();
        group.add_ids(valid ? static_cast<uint64_t>(block.id())
                            : std::numeric_limits<uint64_t>::max());
      }
    }
  } else {
    const size_t shared_num = kv_state.shared_blocks_num(kFlatBlockType);
    const auto blocks = kv_state.blocks(kFlatBlockType).slice(shared_num);
    auto& group = add_transfer_group(groups, kFlatBlockType, blocks.size());
    group.set_remote_shared_num(static_cast<uint32_t>(shared_num));
    if (virtual_memory_block_ids != nullptr) {
      virtual_memory_block_ids->reserve(virtual_memory_block_ids->size() +
                                        blocks.size());
    }
    for (const auto& block : blocks) {
      const int32_t block_id = block.id();
      group.add_ids(static_cast<uint64_t>(block_id));
      if (virtual_memory_block_ids != nullptr) {
        virtual_memory_block_ids->push_back(block_id);
      }
    }
  }
  if (linear_id >= 0) {
    add_transfer_group(groups, kLinearBlockType, kLinearSlotCount)
        .add_ids(static_cast<uint64_t>(linear_id));
  }
}

void append_pd_kv_transfer_groups(const KVCacheState& kv_state,
                                  bool include_linear_state,
                                  proto::DisaggGenerationsRequest* request) {
  int32_t linear_id = -1;
  if (include_linear_state) {
    linear_id = kv_state.get_linear_block_id();
    CHECK_GE(linear_id, 0) << "Prefill did not allocate a linear-state slot.";
  }

  auto& groups = *request->mutable_source_groups();
  constexpr BlockType kFlatBlockExportOrder[] = {kFlatBlockType};
  const bool grouped = kv_state.has_multi_block_export();
  const auto block_types =
      grouped ? std::span<const BlockType>(kMultiBlockExportOrder)
              : std::span<const BlockType>(kFlatBlockExportOrder);
  for (const BlockType block_type : block_types) {
    const auto blocks = kv_state.blocks(block_type);
    if (grouped && blocks.empty()) {
      continue;
    }
    auto& group = add_transfer_group(groups, block_type, blocks.size());
    for (const auto& block : blocks) {
      if (!block.is_valid()) {
        CHECK(grouped);
        continue;
      }
      group.add_ids(static_cast<uint64_t>(block.id()));
    }
  }
  if (linear_id >= 0) {
    add_transfer_group(groups, kLinearBlockType, kLinearSlotCount)
        .add_ids(static_cast<uint64_t>(linear_id));
  }
}

}  // namespace xllm
