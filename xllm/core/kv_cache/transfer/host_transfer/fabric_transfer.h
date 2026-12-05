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
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/storage/kv_tensor_allocator.h"
#include "core/kv_cache/transfer/host_transfer/transfer.h"

namespace xllm {

class ProcessGroup;
class KVCache;
struct CacheTensorLayoutContext;

class FabricHostAllocator final : public KVTensorAllocator {
 public:
  struct Binding {
    torch::jit::Object pool;
    bool write_owner;
  };

  explicit FabricHostAllocator(int32_t device_index,
                               ProcessGroup* world_group = nullptr,
                               int32_t workers_per_dp = 1);
  bool is_shared() const { return world_group_ != nullptr; }
  void set_shard_layout(const CacheTensorLayoutContext& context,
                        int32_t split_rank,
                        BlockType type,
                        const std::vector<KVCache*>& layers);
  void finish_registration();
  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override;
  const Binding& binding(const torch::Tensor& host) const;

 private:
  std::pair<int64_t, bool> share_storage(int32_t tp_owner, int64_t bytes);

  int32_t device_index_;
  ProcessGroup* world_group_;
  int32_t workers_per_dp_;
  int32_t split_rank_ = 0;
  std::map<KVCacheTensorRole::Value, int32_t> tp_owners_;
  std::vector<torch::jit::Object> storage_owners_;
  std::unordered_map<const void*, Binding> pools_;
};

std::unique_ptr<HostKVTransfer> create_fabric_host_kv_transfer(
    HostKVLayout layout,
    const Device& device,
    const Stream& compute_stream,
    uint32_t layer_copy_batches,
    const FabricHostAllocator& allocator);

}  // namespace xllm
