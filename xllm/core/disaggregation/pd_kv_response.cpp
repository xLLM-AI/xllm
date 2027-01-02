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
#include <utility>
#include <vector>

#include "core/framework/request/sequence_kv_state.h"
#include "core/kv_cache/block/block.h"

namespace xllm {
namespace {

using TransferGroups =
    google::protobuf::RepeatedPtrField<proto::KVTransferGroup>;

void append_groups(const KVCacheState& state,
                   bool include_linear,
                   TransferGroups& groups,
                   bool destination,
                   std::vector<int32_t>* virtual_memory_block_ids) {
  bool has_linear = false;
  for (const auto& partition : state.pd_partitions()) {
    const BlockType type = partition.type;
    if (type == BlockType::EMBEDDING ||
        (type == BlockType::LINEAR && !include_linear)) {
      continue;
    }
    auto& group = *groups.Add();
    group.set_group_id(cache_group_id(type));
    auto blocks = partition.blocks;
    if (type == BlockType::LINEAR) {
      const Block& live = blocks.back();
      CHECK(live.is_valid()) << "Missing linear-state slot";
      group.add_ids(static_cast<uint64_t>(live.id()));
      has_linear = true;
      continue;
    }
    if (!destination && type == BlockType::SWA) {
      // PULL omits expired positions. Only a contiguous live suffix can be
      // aligned to the end of the decode window.
      size_t begin = blocks.size();
      while (begin > 0 && blocks[begin - 1].is_valid()) {
        --begin;
      }
      blocks = blocks.slice(begin);
    }
    if (destination) {
      group.set_remote_shared_num(
          static_cast<uint32_t>(partition.shared_blocks));
      if (type == BlockType::KV) {
        blocks = blocks.slice(partition.shared_blocks);
        if (virtual_memory_block_ids) {
          virtual_memory_block_ids->reserve(virtual_memory_block_ids->size() +
                                            blocks.size());
        }
      }
    }
    group.mutable_ids()->Reserve(static_cast<int32_t>(blocks.size()));
    for (const auto& block : blocks) {
      if (!block.is_valid()) {
        CHECK(type == BlockType::SWA) << "Invalid block under a non-SWA leaf";
        // Decode advertises logical positions. Prefill sends only live IDs.
        if (destination) {
          group.add_ids(std::numeric_limits<uint64_t>::max());
        }
        continue;
      }
      group.add_ids(static_cast<uint64_t>(block.id()));
      if (type == BlockType::KV && virtual_memory_block_ids) {
        virtual_memory_block_ids->push_back(block.id());
      }
    }
  }
  CHECK(!include_linear || has_linear) << "Missing linear-state slot";
}

std::vector<KVTransferMapping> decode_groups(const TransferGroups& groups) {
  std::vector<KVTransferMapping> mappings;
  mappings.reserve(groups.size());
  for (const auto& group : groups) {
    auto& mapping = mappings.emplace_back();
    mapping.group_id = group.group_id();
    mapping.remote_ids.assign(group.ids().begin(), group.ids().end());
    mapping.remote_shared_num = group.remote_shared_num();
  }
  return mappings;
}

}  // namespace

void append_pd_kv_transfer_groups(
    const KVCacheState& kv_state,
    bool include_linear_state,
    proto::DisaggResponse* response,
    std::vector<int32_t>* virtual_memory_block_ids) {
  append_groups(kv_state,
                include_linear_state,
                *response->mutable_groups(),
                /*destination=*/true,
                virtual_memory_block_ids);
}

void append_pd_kv_transfer_groups(const KVCacheState& kv_state,
                                  bool include_linear_state,
                                  proto::DisaggGenerationsRequest* request) {
  append_groups(kv_state,
                include_linear_state,
                *request->mutable_source_groups(),
                /*destination=*/false,
                /*virtual_memory_block_ids=*/nullptr);
}

std::optional<TransferKVInfo> decode_pd_push_destination(
    const proto::DisaggResponse& response,
    int32_t kv_split_size) {
  TransferKVInfo info;
  info.dp_rank = response.dp_rank();
  info.rank_local_mapping = kv_split_size > 1;
  info.mappings = decode_groups(response.groups());
  if (info.mappings.empty()) {
    return std::nullopt;
  }
  int32_t flat_blocks = 0;
  for (const auto& mapping : info.mappings) {
    const auto type = block_type_from_cache_group_id(mapping.group_id);
    if (!type) {
      return std::nullopt;
    }
    if (*type == BlockType::KV) {
      flat_blocks = static_cast<int32_t>(mapping.remote_ids.size());
    } else if (is_kv_split_cache_block_type(*type)) {
      info.rank_local_mapping = false;
    }
  }
  const auto& remote_offsets = response.virtual_kv_cache_layer_global_offsets();
  auto& offsets = info.dst_virtual_kv_cache_layer_global_offsets;
  offsets.reserve(remote_offsets.size());
  for (const auto& layer_offsets : remote_offsets) {
    if (layer_offsets.k_offsets().size() != flat_blocks ||
        layer_offsets.v_offsets().size() != flat_blocks ||
        (!layer_offsets.index_offsets().empty() &&
         layer_offsets.index_offsets().size() != flat_blocks)) {
      return std::nullopt;
    }
    VirtualKVCacheLayerGlobalOffsets layer;
    layer.k_offsets.assign(layer_offsets.k_offsets().begin(),
                           layer_offsets.k_offsets().end());
    layer.v_offsets.assign(layer_offsets.v_offsets().begin(),
                           layer_offsets.v_offsets().end());
    layer.index_offsets.assign(layer_offsets.index_offsets().begin(),
                               layer_offsets.index_offsets().end());
    offsets.emplace_back(std::move(layer));
  }
  return info;
}

std::vector<KVTransferMapping> decode_pd_pull_source(
    const proto::DisaggGenerationsRequest& request) {
  return decode_groups(request.source_groups());
}

}  // namespace xllm
