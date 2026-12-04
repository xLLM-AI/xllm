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

#include "core/kv_cache/transfer/pd_cache_transfer.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

#include "core/util/utils.h"

namespace xllm {

PDCacheTransfer::PDCacheTransfer(TransferKVInfo info)
    : direction_(Direction::SEND), target_tokens_(0), info_(std::move(info)) {
  next_block_indices_.reserve(info_.mappings.size());
  for (const KVTransferMapping& mapping : info_.mappings) {
    CHECK(
        next_block_indices_.emplace(mapping.group_id, mapping.remote_shared_num)
            .second)
        << "Duplicate PD send group " << mapping.group_id
        << ", request_id=" << info_.request_id;
    const auto block_type = block_type_from_cache_group_id(mapping.group_id);
    if (block_type == BlockType::LINEAR || block_type == BlockType::EMBEDDING) {
      CHECK_LE(mapping.remote_ids.size(), 1U)
          << "Sequence-scoped KV mapping, group_id=" << mapping.group_id;
    }
    if (block_type == BlockType::KV) {
      for (const auto& layer :
           info_.dst_virtual_kv_cache_layer_global_offsets) {
        CHECK_EQ(layer.k_offsets.size(), mapping.remote_ids.size());
        CHECK_EQ(layer.v_offsets.size(), mapping.remote_ids.size());
        CHECK(layer.index_offsets.empty() ||
              layer.index_offsets.size() == mapping.remote_ids.size());
      }
    }
  }
}

PDCacheTransfer::PDCacheTransfer(size_t target_tokens,
                                 Slice<BlockGroup> groups,
                                 std::shared_ptr<KVCacheBlockLease> lease)
    : direction_(Direction::RECEIVE),
      target_tokens_(target_tokens),
      lease_(std::move(lease)) {
  destination_ids_.reserve(groups.size());
  for (const BlockGroup& group : groups) {
    std::vector<int32_t>& ids = destination_ids_[cache_group_id(group.type)];
    if (group.type == BlockType::LINEAR || group.type == BlockType::EMBEDDING) {
      if (!group.blocks.empty()) {
        const Block& block = group.type == BlockType::LINEAR
                                 ? group.blocks.back()
                                 : group.blocks.front();
        ids.emplace_back(block.is_valid() ? block.id() : -1);
      }
      continue;
    }
    ids.reserve(group.blocks.size());
    for (const Block& block : group.blocks) {
      ids.emplace_back(block.is_valid() ? block.id() : -1);
    }
  }
}

bool PDCacheTransfer::complete() {
  if (!pending()) {
    return false;
  }
  state_ = State::COMPLETE;
  return true;
}

void PDCacheTransfer::cancel() {
  if (pending()) {
    state_ = State::CANCELLED;
  }
}

bool PDCacheTransfer::prepare_pull(std::vector<KVTransferMapping> mappings) {
  if (!receiving() || !pending()) {
    return false;
  }
  for (KVTransferMapping& mapping : mappings) {
    const std::optional<BlockType> block_type =
        block_type_from_cache_group_id(mapping.group_id);
    if (!block_type.has_value()) {
      LOG(ERROR) << "Unknown source KV transfer group, group_id="
                 << mapping.group_id;
      return false;
    }

    const auto ids_it = destination_ids_.find(mapping.group_id);
    if (ids_it == destination_ids_.end()) {
      if (mapping.remote_ids.empty()) {
        mapping.local_ids.clear();
        continue;
      }
      LOG(ERROR) << "Missing local KV transfer group, group_id="
                 << mapping.group_id;
      return false;
    }
    const std::vector<int32_t>& ids = ids_it->second;
    const size_t local_begin =
        *block_type == BlockType::SWA
            ? ids.size() - std::min(ids.size(), mapping.remote_ids.size())
            : 0;
    mapping.local_ids.clear();
    mapping.local_ids.reserve(ids.size() - local_begin);
    for (size_t index = local_begin; index < ids.size(); ++index) {
      if (ids[index] >= 0) {
        mapping.local_ids.emplace_back(static_cast<uint64_t>(ids[index]));
      }
    }
    if (mapping.local_ids.size() != mapping.remote_ids.size()) {
      LOG(ERROR) << "PULL KV mapping size mismatch, group_id="
                 << mapping.group_id << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return false;
    }
  }
  info_.mappings = std::move(mappings);
  return true;
}

std::optional<TransferKVInfo> PDCacheTransfer::build_push(
    Slice<BlockGroup> groups,
    uint32_t seq_len,
    uint32_t kv_split_size) {
  if (receiving() || !pending()) {
    return std::nullopt;
  }
  const TransferKVInfo& full_info = info_;

  TransferKVInfo info;
  info.mappings.reserve(full_info.mappings.size());
  const auto& full_offsets =
      full_info.dst_virtual_kv_cache_layer_global_offsets;
  const bool has_offsets = !full_offsets.empty();
  bool has_transfer = false;

  for (const KVTransferMapping& full_mapping : full_info.mappings) {
    const std::optional<BlockType> block_type =
        block_type_from_cache_group_id(full_mapping.group_id);
    if (!block_type.has_value()) {
      LOG(ERROR) << "Unknown KV cache transfer group: "
                 << full_mapping.group_id;
      continue;
    }

    auto& step_mapping = info.mappings.emplace_back();
    step_mapping.group_id = full_mapping.group_id;
    step_mapping.remote_shared_num = full_mapping.remote_shared_num;
    if (full_mapping.remote_ids.empty()) {
      continue;
    }
    const auto group =
        std::ranges::find(groups, *block_type, &BlockGroup::type);
    if (group == groups.end()) {
      continue;
    }
    const Slice<Block> blocks = group->blocks;
    if (*block_type == BlockType::LINEAR ||
        *block_type == BlockType::EMBEDDING) {
      if (blocks.empty()) {
        continue;
      }
      const Block& block =
          *block_type == BlockType::LINEAR ? blocks.back() : blocks.front();
      if (!block.is_valid()) {
        continue;
      }
      step_mapping.local_ids.emplace_back(static_cast<uint64_t>(block.id()));
      step_mapping.remote_ids = full_mapping.remote_ids;
      has_transfer = true;
      continue;
    }

    const auto reversed_blocks = blocks | std::views::reverse;
    const auto last_valid_block = std::ranges::find_if(
        reversed_blocks, [](const Block& block) { return block.is_valid(); });
    if (last_valid_block == reversed_blocks.end() ||
        last_valid_block->size() == 0) {
      continue;
    }
    const uint32_t block_size = last_valid_block->size();
    const bool is_flat_kv = *block_type == BlockType::KV;
    size_t& cursor = next_block_indices_.at(full_mapping.group_id);
    const size_t next_transfer_idx = cursor;
    const size_t win_end =
        static_cast<size_t>(util::ceil_div(seq_len, block_size));
    const size_t map_end = std::min(win_end, blocks.size());
    const size_t remote_stride = is_kv_split_cache_block_type(*block_type) &&
                                         !full_info.rank_local_mapping
                                     ? kv_split_size
                                     : 1;
    CHECK_GT(remote_stride, static_cast<size_t>(0));
    const size_t remote_shared_num =
        static_cast<size_t>(full_mapping.remote_shared_num);
    if (next_transfer_idx >= map_end) {
      continue;
    }
    // Flat KV responses omit D-side shared blocks, while grouped responses
    // preserve their full logical tables (including SWA placeholders).
    const size_t remote_origin = is_flat_kv ? remote_shared_num : 0;
    const size_t remote_end = (map_end - remote_origin) * remote_stride;
    CHECK_GE(util::align_up(full_mapping.remote_ids.size(), remote_stride),
             remote_end)
        << "KV remote id coverage shortage, request_id=" << full_info.request_id
        << ", group_id=" << full_mapping.group_id
        << ", remote_size=" << full_mapping.remote_ids.size()
        << ", remote_end=" << remote_end << ", remote_stride=" << remote_stride
        << ", remote_shared_num=" << remote_shared_num;

    const size_t stable_end = seq_len / block_size;
    cursor = std::max(next_transfer_idx, std::min(stable_end, map_end));
    const size_t block_count = map_end - next_transfer_idx;
    step_mapping.local_ids.reserve(block_count);
    step_mapping.remote_ids.reserve(block_count * remote_stride);
    const bool copy_offsets = is_flat_kv && has_offsets;
    std::vector<size_t> remote_idxs;
    if (copy_offsets) {
      remote_idxs.reserve(block_count * remote_stride);
    }
    for (size_t local_idx = next_transfer_idx; local_idx < map_end;
         ++local_idx) {
      const int32_t local_id = blocks[local_idx].id();
      if (local_id < 0) {
        continue;
      }
      const size_t remote_ids_begin = step_mapping.remote_ids.size();
      const size_t remote_idxs_begin = remote_idxs.size();
      bool has_remote_sentinel = false;
      for (size_t offset = 0; offset < remote_stride; ++offset) {
        const size_t remote_idx =
            (local_idx - remote_origin) * remote_stride + offset;
        if (remote_idx >= full_mapping.remote_ids.size()) {
          break;
        }
        if (full_mapping.remote_ids[remote_idx] ==
            std::numeric_limits<uint64_t>::max()) {
          has_remote_sentinel = true;
          break;
        }
        step_mapping.remote_ids.emplace_back(
            full_mapping.remote_ids[remote_idx]);
        if (copy_offsets) {
          remote_idxs.emplace_back(remote_idx);
        }
      }
      if (has_remote_sentinel) {
        step_mapping.remote_ids.resize(remote_ids_begin);
        remote_idxs.resize(remote_idxs_begin);
        continue;
      }
      step_mapping.local_ids.emplace_back(static_cast<uint64_t>(local_id));
    }
    if (!remote_idxs.empty()) {
      auto& step_offsets = info.dst_virtual_kv_cache_layer_global_offsets;
      step_offsets.reserve(step_offsets.size() + full_offsets.size());
      for (const auto& full_layer : full_offsets) {
        auto& layer = step_offsets.emplace_back();
        layer.k_offsets.reserve(remote_idxs.size());
        layer.v_offsets.reserve(remote_idxs.size());
        for (size_t idx : remote_idxs) {
          layer.k_offsets.emplace_back(full_layer.k_offsets[idx]);
          layer.v_offsets.emplace_back(full_layer.v_offsets[idx]);
        }
        if (!full_layer.index_offsets.empty()) {
          layer.index_offsets.reserve(remote_idxs.size());
          for (size_t idx : remote_idxs) {
            layer.index_offsets.emplace_back(full_layer.index_offsets[idx]);
          }
        }
      }
    }
    has_transfer |= !step_mapping.local_ids.empty();
  }
  if (!has_transfer) {
    return TransferKVInfo{};
  }
  info.request_id = full_info.request_id;
  info.rank_local_mapping = full_info.rank_local_mapping;
  info.dp_rank = full_info.dp_rank;
  info.remote_instance_info = full_info.remote_instance_info;
  return info;
}

}  // namespace xllm
