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

#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-store/include/real_client.h>
#pragma pop_macro("BLOCK_SIZE")

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/kv_cache/transfer/kv_store_backend.h"

namespace xllm {

class MooncakeStoreBackend final : public KVStoreBackend {
 public:
  MooncakeStoreBackend() = default;
  ~MooncakeStoreBackend() override;

  bool init(const KVStoreConnectionConfig& config,
            const std::vector<StoreBufferRange>& ranges);
  std::vector<uint8_t> batch_put(
      const std::vector<std::string>& keys,
      const std::vector<StoreBuffer>& buffers) override;
  StoreKeyHits exists(const std::vector<std::string>& keys) override;
  StoreKeyHits batch_get(const std::vector<std::string>& keys,
                         std::vector<StoreBuffer> buffers) override;
  folly::Expected<bool, std::string> get_components(
      const std::string& key,
      const StoreBuffer& buffer,
      const std::vector<size_t>& indices) override;

 private:
  friend class MooncakeStoreBackendTestPeer;

  static std::optional<std::vector<StoreBufferRange>> unique_ranges(
      const std::vector<StoreBufferRange>& ranges);
  static StoreKeyHits get_statuses(const std::vector<size_t>& expected,
                                   const std::vector<int>& results);
  static bool put_succeeded(int result);
  void unregister_ranges();

 private:
  mooncake::ReplicateConfig rep_config_;
  std::shared_ptr<mooncake::RealClient> client_ptr_;
  std::vector<StoreBufferRange> registered_ranges_;
};

}  // namespace xllm
