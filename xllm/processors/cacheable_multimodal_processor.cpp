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

#include "processors/cacheable_multimodal_processor.h"

#include <glog/logging.h>

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace xllm {

CacheableMultimodalProcessor::CacheableMultimodalProcessor(
    std::unique_ptr<MultimodalProcessorBase> inner,
    int64_t max_cache_items)
    : inner_(CHECK_NOTNULL(std::move(inner))), cache_(max_cache_items) {}

bool CacheableMultimodalProcessor::process_prompt(
    std::string& prompt,
    MMData& mm_data,
    std::vector<int32_t>& token_ids,
    bool add_special_tokens) {
  return inner_->process_prompt(prompt, mm_data, token_ids, add_special_tokens);
}

bool CacheableMultimodalProcessor::process_prompt_tokens(
    MMData& mm_data,
    std::vector<int32_t>& token_ids) {
  return inner_->process_prompt_tokens(mm_data, token_ids);
}

std::vector<bool> CacheableMultimodalProcessor::process_prompts(
    std::vector<std::string>& prompts,
    std::vector<MMData>& mm_data,
    std::vector<std::vector<int32_t>>& token_ids,
    bool add_special_tokens) {
  return inner_->process_prompts(
      prompts, mm_data, token_ids, add_special_tokens);
}

bool CacheableMultimodalProcessor::process_multimodal(const MMInput& inputs,
                                                      MMData& data) const {
  std::vector<std::optional<MMDataItem>> cache_hits;
  std::vector<MMInputItem> misses;
  cache_hits.reserve(inputs.size());
  misses.reserve(inputs.size());
  for (const auto& input : inputs.items()) {
    auto& hit = cache_hits.emplace_back();
    if (!input.is_embedding() && input.hash_key) {
      hit = cache_.lookup(*input.hash_key);
    }
    if (!hit) {
      misses.push_back(input);
    }
  }

  const MMInput miss_inputs(std::move(misses));
  MMData miss_data;
  if (!miss_inputs.empty()) {
    if (!inner_->process_multimodal(miss_inputs, miss_data)) {
      return false;
    }
    CHECK_EQ(miss_data.size(), miss_inputs.size())
        << "Multimodal processor returned mismatched item count.";
  }

  auto& miss_items = miss_data.items<MMItemVec>();
  uint32_t type = MMType::NONE;
  MMItemVec items;
  items.reserve(cache_hits.size());
  size_t miss_index = 0;
  for (auto& hit : cache_hits) {
    auto& item = hit ? *hit : miss_items[miss_index];
    if (!hit) {
      if (miss_inputs.items()[miss_index].hash_key) {
        cache_.insert(item);
      }
      ++miss_index;
    }
    type |= item.type();
    items.emplace_back(std::move(item));
  }
  data = MMData(type, std::move(items));
  return true;
}

}  // namespace xllm
