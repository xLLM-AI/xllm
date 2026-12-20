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

#include "core/common/types.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "kv_cache.pb.h"

namespace xllm {

class KVCacheAllocationCodec final {
 public:
  static constexpr uint32_t kVersion = 1;

  // A null layout preserves the shape-only wire format.
  Status encode(const KVCacheShape& shape,
                const ModelCacheLayout* layout,
                proto::AllocateKVCacheRequest* request) const;

  Status decode(const proto::AllocateKVCacheRequest& request,
                KVCacheShape* shape) const;

  // Versioned requests must describe exactly the storage the worker would bind.
  Status validate(const proto::KVCacheAllocation& allocation,
                  const ModelCacheLayout& layout) const;

 private:
  void encode_layout(const ModelCacheLayout& layout,
                     proto::KVCacheAllocation* allocation) const;
};

}  // namespace xllm
