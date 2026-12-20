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
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"

namespace xllm {

class ModelArgs;
class WorkerClient;
namespace runtime {
class Options;
}

struct KVCachePlan {
  KVCacheCapacity capacity;
  std::optional<VmmKVLayout> vmm_layout;
};

// Plans one engine's cache against its workers' memory. Model capacity rules
// stay in KVCacheEstimator; this runtime boundary supplies memory observations
// and prepares the shared VMM resources before manager construction.
class KVCapacityPlanner final {
 public:
  KVCapacityPlanner(
      const ModelArgs& model_args,
      const runtime::Options& options,
      torch::ScalarType dtype,
      int64_t world_size,
      const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
      int64_t reserved_memory_bytes = 0);

  // The draft contributes its estimate to the target's pool.
  KVCacheCapacity estimate() const;
  KVCachePlan plan(const KVCacheCapacity* draft = nullptr) const;

  // The pool reserves resident state bytes and returns the available page
  // count.
  static std::optional<VmmKVLayout> prepare_virtual_memory(
      const runtime::Options& options,
      KVCacheCapacity& target,
      const KVCacheCapacity* draft,
      const std::function<size_t(int64_t)>& prepare_pool);

 private:
  KVCacheEstimateContext observe_memory() const;

  const ModelArgs& model_args_;
  const runtime::Options& options_;
  const std::vector<std::shared_ptr<WorkerClient>>& worker_clients_;
  torch::ScalarType dtype_;
  int64_t world_size_;
  int64_t reserved_memory_bytes_;
};

}  // namespace xllm
