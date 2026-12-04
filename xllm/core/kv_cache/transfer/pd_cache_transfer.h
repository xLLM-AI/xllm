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
#include <memory>
#include <unordered_map>
#include <vector>

#include "core/common/types.h"
#include "core/kv_cache/block/block.h"
#include "core/util/slice.h"

namespace xllm {

// Receive destinations stay pinned until the last asynchronous user retires;
// each send chunk pins its own sources. Cancellation withdraws publication
// without releasing active I/O.
class PDCacheTransfer final {
 public:
  struct BlockGroup {
    BlockType type;
    Slice<Block> blocks;
  };

  // A prepared chunk pins source pages. The operation records progress
  // once the forward is submitted and does not retain completed chunks.
  struct Chunk {
    TransferKVInfo info;
    std::shared_ptr<KVCacheBlockLease> lease;
    std::unordered_map<int32_t, size_t> next_block_indices;
  };

  explicit PDCacheTransfer(TransferKVInfo info);
  PDCacheTransfer(size_t target_tokens,
                  Slice<BlockGroup> groups,
                  std::shared_ptr<KVCacheBlockLease> lease);

  PDCacheTransfer(const PDCacheTransfer&) = delete;
  PDCacheTransfer& operator=(const PDCacheTransfer&) = delete;

  Chunk build_push(Slice<BlockGroup> groups,
                   uint32_t seq_len,
                   uint32_t kv_split_size,
                   std::shared_ptr<KVCacheBlockLease> lease) const;
  void submit_push(const Chunk& chunk, std::shared_future<void> receipt);
  void wait_for_push() const;
  bool prepare_pull(std::vector<KVTransferMapping> mappings);

  bool complete();
  void cancel();
  bool pending() const { return state_ == State::PENDING; }
  bool receiving() const { return direction_ == Direction::RECEIVE; }
  size_t target_tokens() const { return target_tokens_; }
  const TransferKVInfo& info() const { return info_; }
  size_t next_block_idx(BlockType type) const;

 private:
  enum class Direction : uint8_t {
    SEND,
    RECEIVE,
  };

  enum class State : uint8_t {
    PENDING,
    COMPLETE,
    CANCELLED,
  };

  const Direction direction_;
  const size_t target_tokens_;
  State state_ = State::PENDING;
  TransferKVInfo info_;
  std::unordered_map<int32_t, size_t> next_block_indices_;
  std::unordered_map<int32_t, std::vector<int32_t>> destination_ids_;
  std::shared_ptr<KVCacheBlockLease> lease_;
  std::vector<std::shared_future<void>> push_receipts_;
};

}  // namespace xllm
