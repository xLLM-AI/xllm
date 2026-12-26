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
#include <memory>

namespace xllm {

class DistributedWorkerManager;
class KVCacheManager;
class KVCapacityPlanner;
class KVTransferCoordinatorBase;
class ModelArgs;
namespace runtime {
class Options;
}

std::unique_ptr<KVCacheManager> initialize_kv_cache(
    const ModelArgs& model_args,
    const runtime::Options& runtime_options,
    torch::ScalarType dtype,
    int64_t reserved_memory_bytes,
    const DistributedWorkerManager& workers,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
    const KVCapacityPlanner* draft_planner);

void connect_global_kv_store(KVCacheManager& manager,
                             const runtime::Options& options,
                             const DistributedWorkerManager& workers);

}  // namespace xllm
