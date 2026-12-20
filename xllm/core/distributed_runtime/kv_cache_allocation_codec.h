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
#include <optional>

#include "core/common/types.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "kv_cache.pb.h"

namespace xllm {

inline constexpr uint32_t kKVCacheAllocationVersion = 1;

// A null layout requests the legacy wire format even on an upgraded worker.
Status encode_kv_cache_request(const KVCacheShape& shape,
                               const ModelCacheLayout* layout,
                               std::optional<uint32_t> worker_version,
                               proto::AllocateKVCacheRequest* request);

// Resolve the worker layout only for versioned requests. During the read-first
// rollout the existing allocator may run only if it would bind identical
// storage.
Status decode_kv_cache_request(
    const proto::AllocateKVCacheRequest& request,
    const std::function<std::optional<ModelCacheLayout>(const KVCacheShape&)>&
        resolve_layout,
    KVCacheShape* shape);

}  // namespace xllm
