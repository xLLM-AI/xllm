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
#include <string>

namespace xllm {

// Reserves physical KV page capacity shared with weights and other models.
// Counts are physical pages in the selected DP group's worker pools. Methods
// must not call into the KV page allocator while holding their budget lock.
// Reservations outlive mapping calls until rollback or unmap is confirmed.
class KVCachePageBudget {
 public:
  virtual ~KVCachePageBudget() = default;

  virtual bool try_reserve_pages(const std::string& model_id,
                                 int32_t dp_rank,
                                 size_t physical_pages) = 0;
  virtual void release_pages(const std::string& model_id,
                             int32_t dp_rank,
                             size_t physical_pages) = 0;
  virtual size_t available_pages(const std::string& model_id,
                                 int32_t dp_rank) const = 0;
};

}  // namespace xllm
