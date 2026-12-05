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

#include <unordered_map>

#include "core/kv_cache/block/composite_block_manager.h"

namespace xllm {

class Sequence;

// A copy budget is expressed in dense KV (or C128) blocks. Every required
// partition of a unit must already have a destination for that unit to be free.
class PrefillRestoreSources {
 public:
  size_t shared_units(const Sequence& seq,
                      const CompositeBlockManager& layout,
                      size_t target) const;

 protected:
  class Page final {
   public:
    int32_t rank;
    BlockType type;
    size_t index;
    XXH3Key hash;
    bool operator==(const Page&) const = default;
  };
  class PageHash final {
   public:
    size_t operator()(const Page& page) const;
  };
  virtual bool available(const Page& page, const Sequence& seq) const = 0;
  virtual ~PrefillRestoreSources() = default;
};

// Candidate order is speculative. The real allocation uses only destinations
// created during this scheduling round on the sequence's chosen device DP.
class PrefillRestoreEstimate final : public PrefillRestoreSources {
 public:
  void offer(const Sequence& seq,
             const CompositeBlockManager& host,
             size_t target);

 private:
  bool available(const Page& page, const Sequence& seq) const override;
  std::unordered_map<Page, size_t, PageHash> first_donor_;
  std::unordered_map<const Sequence*, size_t> order_;
};

class PrefillRestoreBatch final : public PrefillRestoreSources {
 public:
  ~PrefillRestoreBatch() override;
  void record(const Sequence& seq,
              BlockType type,
              size_t index,
              const Block& destination);
  size_t shared_pages(const Sequence& seq,
                      const BlockManager& leaf,
                      size_t target) const;
  bool allocate(Sequence& seq,
                CompositeBlockManager& device,
                size_t target) const;

 private:
  bool available(const Page& page, const Sequence&) const override;
  std::unordered_map<Page, Block, PageHash> pages_;
};

}  // namespace xllm
