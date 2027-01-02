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
#include <span>
#include <utility>
#include <vector>

#include "core/util/utils.h"

namespace xllm {
namespace {

constexpr auto kExpiredWindowBlock = std::numeric_limits<uint64_t>::max();

// Match the complete peer table before constructing any worker mappings.
// The peer can list the slots in a different order. Embeddings normally
// travel with the first token, outside the KV protocol.
template <typename Partition>
std::vector<const Partition*> bind_partitions(
    Slice<Partition> partitions,
    const std::vector<KVTransferMapping>& mappings) {
  std::vector<const Partition*> bindings;
  bindings.reserve(mappings.size());
  for (const auto& mapping : mappings) {
    const auto* partition =
        std::ranges::find_if(partitions, [&](const Partition& local) {
          return cache_group_id(local.type) == mapping.group_id;
        });
    if (partition == partitions.end() ||
        std::ranges::find(bindings, partition) != bindings.end()) {
      LOG(ERROR) << "Missing or duplicate PD partition binding, group_id="
                 << mapping.group_id;
      return {};
    }
    bindings.push_back(partition);
  }
  for (const auto& partition : partitions) {
    if (partition.type != BlockType::EMBEDDING &&
        std::ranges::find(bindings, &partition) == bindings.end()) {
      LOG(ERROR) << "Missing PD mapping for cache partition "
                 << partition.id.model_id << "/" << partition.id.ordinal;
      return {};
    }
  }
  return bindings;
}

void append_virtual_kv_cache_global_offsets(
    TransferKVInfo* info,
    const TransferKVInfo& full_info,
    const std::vector<size_t>& remote_idxs) {
  info->dst_virtual_kv_cache_layer_global_offsets.reserve(
      full_info.dst_virtual_kv_cache_layer_global_offsets.size());
  for (const VirtualKVCacheLayerGlobalOffsets& full_layer :
       full_info.dst_virtual_kv_cache_layer_global_offsets) {
    VirtualKVCacheLayerGlobalOffsets layer;
    layer.k_offsets.reserve(remote_idxs.size());
    layer.v_offsets.reserve(remote_idxs.size());
    if (!full_layer.index_offsets.empty()) {
      layer.index_offsets.reserve(remote_idxs.size());
    }
    for (size_t remote_idx : remote_idxs) {
      layer.k_offsets.emplace_back(full_layer.k_offsets[remote_idx]);
      layer.v_offsets.emplace_back(full_layer.v_offsets[remote_idx]);
      if (!full_layer.index_offsets.empty()) {
        layer.index_offsets.emplace_back(full_layer.index_offsets[remote_idx]);
      }
    }
    info->dst_virtual_kv_cache_layer_global_offsets.emplace_back(
        std::move(layer));
  }
}

}  // namespace

PDCacheTransfer::PDCacheTransfer(TransferKVInfo info)
    : state_(State::SENDING), target_tokens_(0), info_(std::move(info)) {}

PDCacheTransfer::PDCacheTransfer(size_t target_tokens,
                                 Slice<Partition> partitions,
                                 std::shared_ptr<KVCacheBlockLease> lease)
    : state_(State::RECEIVING),
      target_tokens_(target_tokens),
      lease_(std::move(lease)) {
  destinations_.reserve(partitions.size());
  for (const auto& partition : partitions) {
    auto& destination = destinations_.emplace_back(
        Destination{partition.id, partition.type, {}});
    auto blocks = partition.blocks;
    if (!blocks.empty() && partition.type == BlockType::LINEAR) {
      blocks = blocks.slice(blocks.size() - 1);
    } else if (!blocks.empty() && partition.type == BlockType::EMBEDDING) {
      blocks = blocks.slice(0, 1);
    }
    destination.ids.reserve(blocks.size());
    for (const Block& block : blocks) {
      destination.ids.emplace_back(block.is_valid() ? block.id() : -1);
    }
  }
}

bool PDCacheTransfer::retire() {
  if (state_ == State::SEND_RETIRED || state_ == State::RECEIVE_RETIRED) {
    return false;
  }
  state_ = receiving() ? State::RECEIVE_RETIRED : State::SEND_RETIRED;
  return true;
}

bool PDCacheTransfer::prepare_pull(std::vector<KVTransferMapping> mappings) {
  if (state_ != State::RECEIVING) {
    return false;
  }
  const auto bindings = bind_partitions<Destination>(destinations_, mappings);
  if (bindings.empty()) {
    return false;
  }
  for (size_t i = 0; i < mappings.size(); ++i) {
    auto& mapping = mappings[i];
    const Destination& destination = *bindings[i];
    const auto& ids = destination.ids;
    size_t local_begin = 0;
    if (destination.type == BlockType::SWA) {
      // Prefill can retain earlier blocks for its last chunk. Decode needs
      // every resident window row, including the compressor state.
      while (local_begin < ids.size() && ids[local_begin] < 0) {
        ++local_begin;
      }
      const size_t required = ids.size() - local_begin;
      if (mapping.remote_ids.size() > required &&
          mapping.remote_ids.size() <= ids.size()) {
        mapping.remote_ids.erase(mapping.remote_ids.begin(),
                                 mapping.remote_ids.end() - required);
      }
    }
    mapping.local_ids.clear();
    mapping.local_ids.reserve(ids.size() - local_begin);
    for (size_t index = local_begin; index < ids.size(); ++index) {
      if (ids[index] < 0) {
        return false;
      }
      mapping.local_ids.emplace_back(static_cast<uint64_t>(ids[index]));
    }
    if (mapping.local_ids.empty() ||
        mapping.local_ids.size() != mapping.remote_ids.size() ||
        std::ranges::find(mapping.remote_ids, kExpiredWindowBlock) !=
            mapping.remote_ids.end()) {
      LOG(ERROR) << "Incomplete PULL KV mapping, group_id=" << mapping.group_id
                 << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return false;
    }
  }
  info_.mappings = std::move(mappings);
  return true;
}

PDCacheTransfer::Chunk PDCacheTransfer::build_push(
    Slice<Partition> partitions,
    uint32_t seq_len,
    uint32_t kv_split_size,
    std::shared_ptr<KVCacheBlockLease> lease) {
  if (state_ != State::SENDING) {
    return {};
  }
  const TransferKVInfo& full_info = info_;

  const auto bindings = bind_partitions(partitions, full_info.mappings);
  if (bindings.empty()) {
    state_ = State::SEND_FAILED;
    return {};
  }

  Chunk chunk;
  chunk.lease = std::move(lease);
  TransferKVInfo& info = chunk.info;
  info.mappings.reserve(full_info.mappings.size());
  info.request_id = full_info.request_id;
  info.rank_local_mapping = full_info.rank_local_mapping;
  info.dp_rank = full_info.dp_rank;
  info.remote_instance_info = full_info.remote_instance_info;

  for (size_t i = 0; i < bindings.size(); ++i) {
    const Partition& partition = *bindings[i];
    const auto& full_mapping = full_info.mappings[i];
    const auto blocks = partition.blocks;
    const BlockType block_type = partition.type;
    KVTransferMapping step_mapping;
    step_mapping.group_id = full_mapping.group_id;
    step_mapping.remote_shared_num = full_mapping.remote_shared_num;
    if (blocks.empty()) {
      LOG(ERROR) << "Missing PD source blocks, group_id="
                 << full_mapping.group_id;
      state_ = State::SEND_FAILED;
      return {};
    }
    if (block_type == BlockType::LINEAR || block_type == BlockType::EMBEDDING) {
      const Block& block =
          block_type == BlockType::LINEAR ? blocks.back() : blocks.front();
      if (!block.is_valid() || full_mapping.remote_ids.size() != 1) {
        LOG(ERROR) << "Invalid sequence-scoped PD mapping, group_id="
                   << full_mapping.group_id;
        state_ = State::SEND_FAILED;
        return {};
      }
      step_mapping.local_ids.emplace_back(static_cast<uint64_t>(block.id()));
      step_mapping.remote_ids = full_mapping.remote_ids;
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    // The latest row is live even after the window's prefix has expired.
    const uint32_t block_size =
        blocks.back().is_valid() ? blocks.back().size() : 0;
    if (block_size == 0) {
      LOG(ERROR) << "Missing live PD source blocks, group_id="
                 << full_mapping.group_id;
      state_ = State::SEND_FAILED;
      return {};
    }

    const bool is_flat_kv = block_type == BlockType::KV;
    const bool uses_kv_split = is_kv_split_cache_block_type(block_type);
    const auto cursor = next_block_indices_.find(partition.id);
    const size_t next_transfer_idx = cursor == next_block_indices_.end()
                                         ? full_mapping.remote_shared_num
                                         : cursor->second;
    const size_t map_end =
        static_cast<size_t>(util::ceil_div(seq_len, block_size));
    if (map_end > blocks.size()) {
      LOG(ERROR) << "Insufficient PD source blocks, request_id="
                 << full_info.request_id
                 << ", group_id=" << full_mapping.group_id;
      state_ = State::SEND_FAILED;
      return {};
    }
    const size_t remote_stride = uses_kv_split && !full_info.rank_local_mapping
                                     ? static_cast<size_t>(kv_split_size)
                                     : 1;
    CHECK_GT(remote_stride, static_cast<size_t>(0));
    const size_t remote_shared_num =
        static_cast<size_t>(full_mapping.remote_shared_num);
    CHECK_GE(next_transfer_idx, remote_shared_num)
        << "P transfer cursor slid below D-side shared prefix, request_id="
        << full_info.request_id << ", group_id=" << full_mapping.group_id
        << ", next_transfer_idx=" << next_transfer_idx
        << ", remote_shared_num=" << remote_shared_num;

    // Flat KV responses omit D-side shared blocks, while grouped responses
    // preserve their full logical tables (including SWA placeholders).
    const size_t remote_origin = is_flat_kv ? remote_shared_num : 0;
    const size_t remote_end =
        map_end > remote_origin ? (map_end - remote_origin) * remote_stride : 0;
    if (util::align_up(full_mapping.remote_ids.size(), remote_stride) <
        remote_end) {
      LOG(ERROR) << "Insufficient PD destination blocks, request_id="
                 << full_info.request_id
                 << ", group_id=" << full_mapping.group_id;
      state_ = State::SEND_FAILED;
      return {};
    }

    const size_t stable_end = static_cast<size_t>(seq_len / block_size);
    if (stable_end > next_transfer_idx) {
      chunk.next_block_indices.emplace(partition.id, stable_end);
    }
    if (next_transfer_idx >= map_end || map_end <= remote_origin) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const size_t block_count = map_end - next_transfer_idx;
    step_mapping.local_ids.reserve(block_count);
    step_mapping.remote_ids.reserve(block_count * remote_stride);
    const bool needs_offsets =
        is_flat_kv &&
        !full_info.dst_virtual_kv_cache_layer_global_offsets.empty();
    std::vector<size_t> remote_idxs;
    if (needs_offsets) {
      remote_idxs.reserve(block_count * remote_stride);
    }
    for (size_t local_idx = next_transfer_idx; local_idx < map_end;
         ++local_idx) {
      const size_t begin = (local_idx - remote_origin) * remote_stride;
      const size_t end =
          std::min(begin + remote_stride, full_mapping.remote_ids.size());
      const auto remote =
          std::span(full_mapping.remote_ids).subspan(begin, end - begin);
      const size_t expired = std::ranges::count(remote, kExpiredWindowBlock);
      if (block_type == BlockType::SWA && expired == remote.size() &&
          end < full_mapping.remote_ids.size()) {
        continue;
      }
      if (!blocks[local_idx].is_valid() || expired != 0) {
        LOG(ERROR) << "Incomplete PD block pair, group_id="
                   << full_mapping.group_id << ", position=" << local_idx;
        state_ = State::SEND_FAILED;
        return {};
      }
      step_mapping.remote_ids.insert(
          step_mapping.remote_ids.end(), remote.begin(), remote.end());
      if (needs_offsets) {
        for (size_t remote_idx = begin; remote_idx < end; ++remote_idx) {
          remote_idxs.emplace_back(remote_idx);
        }
      }
      step_mapping.local_ids.emplace_back(
          static_cast<uint64_t>(blocks[local_idx].id()));
    }
    if (step_mapping.local_ids.empty()) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }
    if (needs_offsets) {
      append_virtual_kv_cache_global_offsets(&info, full_info, remote_idxs);
    }
    info.mappings.emplace_back(std::move(step_mapping));
  }
  chunk.end_tokens = seq_len;
  return chunk;
}

void PDCacheTransfer::submit_push(const Chunk& chunk,
                                  std::shared_future<void> receipt) {
  for (const auto& [id, next] : chunk.next_block_indices) {
    next_block_indices_.insert_or_assign(id, next);
  }
  submitted_tokens_ = std::max<size_t>(submitted_tokens_, chunk.end_tokens);
  push_receipts_.emplace_back(std::move(receipt));
}

bool PDCacheTransfer::wait_for_push(size_t prompt_tokens) const {
  // A failed chunk must not release the reservation while other writes run.
  for (const auto& receipt : push_receipts_) {
    receipt.wait();
  }
  for (const auto& receipt : push_receipts_) {
    receipt.get();
  }
  // A partial tail advances no block cursor. Only an actually submitted
  // final chunk certifies that the last state update reached the peer.
  return !push_failed() && submitted_tokens_ >= prompt_tokens;
}

}  // namespace xllm
