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

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"

namespace xllm {

class MasterStatus;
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
  std::optional<VmmKVLayout> vmm_layout;
};

class KVCapacityPlanner final {
 public:
  struct Model {
    const runtime::Options& options_;
    ModelArgs& args_;
  };

  static KVCachePlan plan(
      const DistributedWorkerManager& distributed_worker_manager,
      MasterStatus status,
      std::span<const Model> models);

  // The pool returns the shared page budget for all virtual partitions.
  static std::optional<VmmKVLayout> prepare_virtual_memory(
      const runtime::Options& options,
      KVCacheCapacity& target,
      const KVCacheCapacity* draft,
      const std::function<size_t()>& prepare_pool);
};

}  // namespace xllm
