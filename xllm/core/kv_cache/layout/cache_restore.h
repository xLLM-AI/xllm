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

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>

namespace xllm {

struct HostCacheRestorePoint {
  size_t restore_target_tokens = 0;
  size_t copy_units = 0;
};

// Half-open logical block positions in one partition at a token boundary.
// Publication can accumulate a partial window before the first full one.
// complete describes the boundary alone, independent of block residency.
struct CheckpointBlockRange {
  size_t begin;
  size_t end;
  bool complete;

  static CheckpointBlockRange history(size_t tokens, size_t stride) {
    return {0, tokens / stride, tokens > 0 && tokens % stride == 0};
  }

  static CheckpointBlockRange window(size_t tokens,
                                     size_t stride,
                                     size_t width) {
    const size_t end = tokens / stride;
    return {
        end - std::min(end, width), end, end >= width && tokens % stride == 0};
  }

  static CheckpointBlockRange recurrent(size_t tokens, size_t stride) {
    if (tokens == 0 || tokens % stride != 0) {
      return {};
    }
    const size_t end = tokens / stride;
    return {end - 1, end, true};
  }

  template <typename IsAvailable>
  bool available(const IsAvailable& is_available) const {
    if (!complete) {
      return false;
    }
    for (size_t index = begin; index < end; ++index) {
      if (!is_available(index)) {
        return false;
      }
    }
    return true;
  }
};

// A dense restore needs every preceding history block. Limits and copy budgets
// are applied in complete token strides, leaving a prompt token for forward.
class DenseCacheRestore final {
 public:
  explicit DenseCacheRestore(size_t token_stride)
      : token_stride_(token_stride) {
    CHECK_GT(token_stride_, 0u);
  }

  static size_t prefix_limit(size_t prompt_tokens) {
    return prompt_tokens == 0 ? 0 : prompt_tokens - 1;
  }

  size_t bounded_tokens(size_t available_tokens, size_t token_limit) const {
    const auto blocks = CheckpointBlockRange::history(
        std::min(available_tokens, token_limit), token_stride_);
    return blocks.end * token_stride_;
  }

  size_t prefix_tokens(size_t matched_blocks, size_t prompt_tokens) const {
    return bounded_tokens(matched_blocks * token_stride_,
                          prefix_limit(prompt_tokens));
  }

  template <typename IsAvailable>
  size_t contiguous_tokens(size_t logical_blocks,
                           IsAvailable is_available) const {
    size_t count = 0;
    while (count < logical_blocks && is_available(count)) {
      ++count;
    }
    return count * token_stride_;
  }

  size_t budgeted_tokens(size_t matched_tokens,
                         size_t resident_blocks,
                         size_t max_copy_blocks) const {
    const size_t matched_blocks = matched_tokens / token_stride_;
    const size_t resident = std::min(resident_blocks, matched_blocks);
    return (resident + std::min(max_copy_blocks, matched_blocks - resident)) *
           token_stride_;
  }

 private:
  size_t token_stride_;
};

// A recurrent restore needs one exact checkpoint, not every earlier slot.
// When paired with dense history, both token boundaries must coincide.
class RecurrentCacheRestore final {
 public:
  explicit RecurrentCacheRestore(size_t checkpoint_stride,
                                 size_t history_stride = 1)
      : checkpoint_stride_(checkpoint_stride), history_stride_(history_stride) {
    CHECK_GT(checkpoint_stride_, 0u);
    CHECK_GT(history_stride_, 0u);
  }

  template <typename IsAvailable>
  size_t select_tokens(size_t token_limit,
                       size_t logical_checkpoints,
                       IsAvailable is_available) const {
    const size_t end =
        std::min(logical_checkpoints, token_limit / checkpoint_stride_);
    for (size_t index = end; index > 0; --index) {
      const size_t tokens = index * checkpoint_stride_;
      const auto checkpoint =
          CheckpointBlockRange::recurrent(tokens, checkpoint_stride_);
      if (tokens % history_stride_ == 0 && checkpoint.available(is_available)) {
        return tokens;
      }
    }
    return 0;
  }

 private:
  size_t checkpoint_stride_;
  size_t history_stride_;
};

// Grouped history restores at a common stride and needs a complete tail window.
// Earlier window slots may be absent. The caller bounds the token limit by
// every dense partition's reach before selecting from the sparse window.
class GroupedCacheRestore final {
 public:
  GroupedCacheRestore(size_t token_stride,
                      size_t window_stride,
                      size_t blocks_per_window)
      : token_stride_(token_stride),
        window_stride_(window_stride),
        blocks_per_window_(blocks_per_window) {
    CHECK_GT(token_stride_, 0u);
    CHECK_GT(window_stride_, 0u);
    CHECK_GT(blocks_per_window_, 0u);
  }

  // A resident prefix supplies the lower bound without requiring its window
  // in the source tier. Only extensions beyond it need a source window.
  template <typename IsAvailable>
  size_t select_tokens(size_t token_limit,
                       size_t logical_window_blocks,
                       IsAvailable is_available,
                       size_t resident_tokens = 0) const {
    size_t tokens =
        std::min(token_limit, logical_window_blocks * window_stride_) /
        token_stride_ * token_stride_;
    while (tokens > resident_tokens) {
      const auto window = CheckpointBlockRange::window(
          tokens, window_stride_, blocks_per_window_);
      if (window.available(is_available)) {
        return tokens;
      }
      tokens -= token_stride_;
    }
    return resident_tokens;
  }

 private:
  size_t token_stride_;
  size_t window_stride_;
  size_t blocks_per_window_;
};

}  // namespace xllm
