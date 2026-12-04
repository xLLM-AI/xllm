/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <torch/csrc/jit/api/object.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "core/kv_cache/storage/kv_tensor_allocator.h"
#include "core/kv_cache/transfer/host_transfer/transfer.h"

namespace xllm {

class FabricHostAllocator final : public KVTensorAllocator {
 public:
  explicit FabricHostAllocator(int32_t device_index);
  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override;
  const torch::jit::Object& pool(const torch::Tensor& host) const;

 private:
  int32_t device_index_;
  std::unordered_map<const void*, torch::jit::Object> pools_;
};

std::unique_ptr<HostKVTransfer> create_fabric_host_kv_transfer(
    HostKVLayout layout,
    const Device& device,
    const Stream& compute_stream,
    uint32_t layer_copy_batches,
    const FabricHostAllocator& allocator);

}  // namespace xllm
