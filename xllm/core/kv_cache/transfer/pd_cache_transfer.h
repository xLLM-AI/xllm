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

#pragma once

#include <cstddef>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <vector>

#include "core/common/types.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/cache_partition.h"
#include "core/util/slice.h"

namespace xllm {

// Receive destinations stay pinned until the last asynchronous user retires;
// each send chunk pins its own sources. Cancellation withdraws publication
// without releasing active I/O.
class PDCacheTransfer final {
 public:
  // The slot is shared with the peer. Only the local partition owns blocks
  // and transfer progress. Block views are borrowed during preparation.
  struct Partition {
    CachePartitionId id;
    BlockType type;
    Slice<Block> blocks;
    size_t shared_blocks = 0;
  };

  // A prepared chunk pins source pages. The operation records progress
  // once the forward is submitted and does not retain completed chunks.
  struct Chunk {
    TransferKVInfo info;
    std::shared_ptr<KVCacheBlockLease> lease;
    std::map<CachePartitionId, size_t> next_block_indices;
    uint32_t end_tokens = 0;
  };

  explicit PDCacheTransfer(TransferKVInfo info);
  PDCacheTransfer(size_t target_tokens,
                  Slice<Partition> partitions,
                  std::shared_ptr<KVCacheBlockLease> lease);

  PDCacheTransfer(const PDCacheTransfer&) = delete;
  PDCacheTransfer& operator=(const PDCacheTransfer&) = delete;

  Chunk build_push(Slice<Partition> partitions,
                   uint32_t seq_len,
                   uint32_t kv_split_size,
                   std::shared_ptr<KVCacheBlockLease> lease);
  void submit_push(const Chunk& chunk, std::shared_future<void> receipt);
  bool wait_for_push(size_t prompt_tokens = 0) const;
  bool push_failed() const { return state_ == State::SEND_FAILED; }
  bool prepare_pull(std::vector<KVTransferMapping> mappings);

  bool retire();
  bool receiving() const {
    return state_ == State::RECEIVING || state_ == State::RECEIVE_RETIRED;
  }
  size_t target_tokens() const { return target_tokens_; }
  const TransferKVInfo& info() const { return info_; }

 private:
  struct Destination {
    CachePartitionId id;
    BlockType type;
    std::vector<int32_t> ids;
  };

  enum class State {
    SENDING,
    SEND_FAILED,
    RECEIVING,
    SEND_RETIRED,
    RECEIVE_RETIRED
  };
  State state_;
  const size_t target_tokens_;
  TransferKVInfo info_;
  std::map<CachePartitionId, size_t> next_block_indices_;
  size_t submitted_tokens_ = 0;
  std::vector<Destination> destinations_;
  std::shared_ptr<KVCacheBlockLease> lease_;
  std::vector<std::shared_future<void>> push_receipts_;
};

}  // namespace xllm
