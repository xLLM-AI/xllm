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

#include <folly/experimental/coro/Task.h>
#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>

#include <chrono>
#include <memory>
#include <optional>
#include <string>

#include "core/kv_cache/transfer/kv_store_backend.h"
#include "kv_cache.pb.h"
#include "lmcache/engine_driven_service.grpc.pb.h"
#include "lmcache/lookup_service.grpc.pb.h"
#include "lmcache/management_service.grpc.pb.h"
#include "lmcache/p2p_service.grpc.pb.h"

namespace xllm::lmcache_client {

namespace mp = ::lmcache::mp;

// One HTTP discovery endpoint identifies one MP server. Both control
// channels and the data path must refer to the same L1 memory pool.
struct Service {
  std::string local_ip;
  std::string control;
  std::string peer;
  std::string advertise_url;
  uint32_t chunk_size = 0;
  bool local = false;
  std::string shm_name;
  int64_t pool_size = 0;
  int64_t l1_alignment = 0;
  size_t prefetch_budget_bytes = 0;
};

class Client final {
 public:
  explicit Client(const KVStoreConnectionConfig& options);
  bool register_layout(
      const mp::RegisterKvCacheEngineDrivenContextRequest& request);
  bool ping(int64_t instance_id);
  void unregister_layout(int64_t instance_id);
  folly::coro::Task<std::optional<int64_t>> lookup(
      const mp::IpcCacheServerKey& key,
      const StoreLookupContext& control);
  folly::coro::Task<bool> free_locks(const mp::IpcCacheServerKey& key);
  folly::coro::Task<bool> end_session(const std::string& id);

  const Service& service() const { return service_; }
  std::chrono::milliseconds timeout() const { return timeout_; }
  bool lock(const mp::P2pLookupAndLockRequest& request,
            mp::P2pQueryLookupResultsResponse& response);
  bool unlock(const mp::P2pUnlockObjectsRequest& request);
  bool reserve(const mp::P2pReserveWriteRequest& request,
               mp::P2pReserveWriteResponse& response);
  bool finish_write(const mp::P2pFinishWriteRequest& request,
                    mp::P2pFinishWriteResponse& response);

 private:
  void configure(grpc::ClientContext& context) const;
  const std::string id_;
  const std::chrono::milliseconds timeout_;
  Service service_;
  std::unique_ptr<mp::P2PService::Stub> peer_;
  std::unique_ptr<mp::LookupService::Stub> lookup_;
  std::unique_ptr<mp::EngineDrivenService::Stub> transfer_;
  std::unique_ptr<mp::ManagementService::Stub> management_;
};

// A native Lookup has one salt. A Worker batch can span several.
size_t salt_index(const proto::StorePrefix& prefix, BlockType type, size_t end);
std::string page_salt(const proto::StorePrefix& prefix,
                      BlockType type,
                      size_t end);

// One session per missing attention range or candidate checkpoint.
std::optional<mp::IpcCacheServerKey> make_key(
    const proto::StorePrefixLayout& layout,
    const proto::StorePrefix& prefix,
    BlockType type,
    size_t begin_page,
    size_t end_page);

}  // namespace xllm::lmcache_client
