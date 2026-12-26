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

#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <optional>

#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/vmm_kv_page_layout.h"

namespace xllm {

class ModelArgs;
class DistributedWorkerManager;
namespace runtime {
class Options;
}

class KVCachePlan final {
 public:
  KVCacheAllocation bind(KVCacheShape shape) const;

  KVCacheCapacity capacity;
  std::optional<KVCacheCapacity> draft_capacity;
  std::optional<VmmKVPageLayout> vmm_layout;
};

class KVCapacityPlanner final {
 public:
  KVCapacityPlanner(const ModelArgs& model_args,
                    const runtime::Options& options,
                    torch::ScalarType dtype,
                    const DistributedWorkerManager& workers,
                    int64_t reserved_memory_bytes = 0);

  KVCachePlan plan(const KVCapacityPlanner* draft_planner = nullptr) const;

 private:
  KVCacheEstimateContext observe_memory() const;
  KVCacheCapacity estimate(int64_t shared_kpool_tail_len = 0) const;

  const ModelArgs& model_args_;
  const runtime::Options& options_;
  const DistributedWorkerManager& workers_;
  torch::ScalarType dtype_;
  int64_t reserved_memory_bytes_;
};

}  // namespace xllm
