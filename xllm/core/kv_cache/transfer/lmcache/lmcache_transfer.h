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

#include <glog/logging.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "core/kv_cache/transfer/kv_store_backend.h"

namespace mooncake {
class TransferEngine;
}

namespace xllm::lmcache_client {
struct Service;

namespace detail {
// TIMEOUT does not cancel DMA. Returning would let the caller recycle Host
// pages and tell the server that its L1 slots can be reused.
template <typename Poll>
auto wait_for_segment(size_t index,
                      std::chrono::steady_clock::time_point deadline,
                      const Poll& poll) {
  auto status = poll();
  using State = decltype(status.s);
  while (status.s == State::WAITING || status.s == State::PENDING) {
    CHECK(std::chrono::steady_clock::now() < deadline)
        << "LMCache TE batch timed out with DMA in flight at segment " << index;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    status = poll();
  }
  CHECK(status.s == State::COMPLETED || status.s == State::FAILED)
      << "LMCache TE DMA completion unconfirmed at segment " << index
      << ", state=" << static_cast<int32_t>(status.s);
  return status;
}
}  // namespace detail

class Object final {
 public:
  std::span<const StoreTransfer> entries;
  int64_t offset;
  int64_t size;
  bool fits(uint64_t pool_size) const;
};

// Both a local SHM mapping and a remote mooncake_te segment address the
// same L1 arena using offsets issued by the server.
class TransferChannel final {
 public:
  explicit TransferChannel(const KVStoreConnectionConfig& options);
  ~TransferChannel();
  bool connect(const Service& service,
               const std::vector<StoreBufferRange>& memory);
  bool transfer(std::span<const Object> objects, bool write);
  const std::string& protocol() const { return protocol_; }

 private:
  struct DigestBuffer;
  DigestBuffer acquire_digests(size_t count);

  std::string protocol_;
  std::string devices_;
  std::unique_ptr<mooncake::TransferEngine> engine_;
  std::mutex digest_mutex_;
  std::vector<DigestBuffer> free_digests_;
  std::vector<void*> registered_;
  uint64_t segment_ = UINT64_MAX;
  uint64_t base_ = 0;
  uint64_t size_ = 0;
  char* mapped_ = nullptr;
};

}  // namespace xllm::lmcache_client
