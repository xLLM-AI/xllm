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

#include "core/kv_cache/prefix/block_hasher.h"

#include <absl/container/inlined_vector.h>
#include <xxHash/xxhash.h>

#include <cstring>
#include <iterator>

#include "core/framework/config/kv_cache_config.h"

namespace xllm {

size_t num_hash_blocks(size_t num_lookahead_tokens,
                       size_t num_tokens,
                       size_t block_size) {
  if (num_tokens < num_lookahead_tokens) {
    return 0;
  }
  return (num_tokens - num_lookahead_tokens) / block_size;
}

void extend_prefix_hashes(const MMData& mm_data,
                          const Slice<int32_t>& token_ids,
                          size_t block_size,
                          std::vector<XXH3Key>& hashes,
                          size_t num_lookahead_tokens) {
  const size_t block_count =
      num_hash_blocks(num_lookahead_tokens, token_ids.size(), block_size);
  const size_t start_block = hashes.size();
  if (block_count <= start_block) {
    return;
  }
  BlockHasher hasher(token_ids, mm_data, block_size, num_lookahead_tokens);
  hashes.reserve(block_count);
  XXH3Key chain_hash = hashes.empty() ? XXH3Key{} : hashes.back();
  for (size_t block_idx = start_block; block_idx < block_count; ++block_idx) {
    hasher.compute(block_idx, chain_hash);
    hashes.emplace_back(chain_hash);
  }
}

BlockHasher::BlockHasher(const Slice<int32_t>& token_ids,
                         const MMData& mm_data,
                         size_t block_size,
                         size_t num_lookahead_tokens)
    : token_ids_(token_ids),
      block_size_(block_size),
      hash_window_size_(block_size + num_lookahead_tokens) {
  if (mm_data.valid()) {
    mm_items_ = mm_data.items<MMItemVec>();
  }
}

void BlockHasher::compute(size_t block_idx, XXH3Key& chain_hash) {
  const auto start_token_idx = static_cast<int32_t>(block_idx * block_size_);
  const auto end_token_idx =
      static_cast<int32_t>(start_token_idx + hash_window_size_);
  const Slice<int32_t> tokens =
      token_ids_.slice(start_token_idx, end_token_idx);
  const size_t token_bytes = tokens.size() * sizeof(int32_t);
  const uint64_t seed = KVCacheConfig::get_instance().xxh3_128bits_seed();
  const void* input = tokens.data();
  size_t input_size = token_bytes;
  if (block_idx != 0) {
    input_size += sizeof(chain_hash.data);
    if (!hash_input_) {
      hash_input_ = std::make_unique_for_overwrite<uint8_t[]>(input_size);
    }
    std::memcpy(hash_input_.get(), chain_hash.data, sizeof(chain_hash.data));
    std::memcpy(hash_input_.get() + sizeof(chain_hash.data),
                tokens.data(),
                token_bytes);
    input = hash_input_.get();
  }
  const XXH128_hash_t digest = XXH3_128bits_withSeed(input, input_size, seed);
  std::memcpy(chain_hash.data, &digest, sizeof(digest));

  if (mm_items_.empty()) {
    return;
  }

  const size_t num_mm_items = mm_items_.size();
  absl::InlinedVector<uint8_t, 4 * XXH3_128BITS_HASH_VALUE_LEN> key_buffer;
  for (size_t item_idx = next_item_idx_; item_idx < num_mm_items; ++item_idx) {
    const auto& state = mm_items_[item_idx].state();
    const auto& pos = state.token_pos();
    const int32_t item_end_token_idx = pos.offset + pos.length;
    if (end_token_idx <= pos.offset) {
      break;
    }
    if (start_token_idx >= item_end_token_idx) {
      next_item_idx_ = item_idx + 1;
      continue;
    }
    if (key_buffer.empty()) {
      key_buffer.insert(key_buffer.end(),
                        std::begin(chain_hash.data),
                        std::end(chain_hash.data));
    }
    const auto& item_hash = state.schedule_data().key.data;
    key_buffer.insert(
        key_buffer.end(), std::begin(item_hash), std::end(item_hash));
    if (item_end_token_idx > end_token_idx) {
      break;
    }
  }
  if (!key_buffer.empty()) {
    chain_hash = hash_bytes(key_buffer.data(), key_buffer.size(), seed);
  }
}

}  // namespace xllm
