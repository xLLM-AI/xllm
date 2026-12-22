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

#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "common/types.h"
#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/model_cache_layout.h"

namespace xllm {

class ModelArgs;
namespace runtime {
class Options;
}

struct KVCacheMemorySnapshot {
  int64_t available_memory = 0;
  int64_t total_memory = 0;
};

// Runtime memory observations; budgeting stays in the estimator.
struct KVCacheEstimateContext {
  torch::ScalarType dtype = torch::kBFloat16;
  int64_t world_size = 1;
  std::vector<KVCacheMemorySnapshot> worker_memory;
  std::optional<int64_t> virtual_memory_cache_size;
  // Future device allocations absent from the worker memory snapshot.
  int64_t reserved_memory_bytes = 0;
  int64_t shared_kpool_tail_len = 0;
};

struct KVCacheEstimateOptions : CacheLayoutConfig {
  int64_t shared_kpool_tail_len = 0;
  int64_t cache_size_in_bytes = 0;
  int64_t max_seqs_per_batch = 0;
  int64_t max_concurrent_requests = 0;
  int64_t max_tokens_per_batch = 0;
  int64_t max_tokens_per_chunk_for_prefill = 0;
  int64_t max_linear_state_cache_slots = 0;
  bool enable_shared_kv_cache = false;
  bool enable_chunked_prefill = true;
  InstanceRole instance_role = InstanceRole::DEFAULT;
  // DP size used to bound the per-group prefill burst when
  // enable_dp_fair_token_budget caps each DP group at
  // max_tokens_per_batch / dp_size tokens per scheduling round.
  int64_t dp_size = 1;
  bool enable_dp_fair_token_budget = false;
};

class KVCacheEstimator final {
 public:
  explicit KVCacheEstimator(const ModelArgs& model_args)
      : model_args_(model_args) {}

  KVCacheCapacity estimate(const runtime::Options& options,
                           const KVCacheEstimateContext& context) const;

 private:
  int64_t estimate_memory_budget(const runtime::Options& options,
                                 const KVCacheEstimateContext& context) const;

  const ModelArgs& model_args_;
};

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options);

KVCacheCapacity estimate_speculative_kv_cache_capacity(
    KVCacheCapacity target_cap,
    const KVCacheCapacity& draft_cap);

}  // namespace xllm
