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

#include "core/kv_cache/transfer/lmcache/lmcache_transfer.h"

#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-transfer-engine/include/transfer_engine.h>
#pragma pop_macro("BLOCK_SIZE")
#include <absl/strings/str_split.h>
#include <fcntl.h>
#include <glog/logging.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zmq.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <msgpack.hpp>
#include <thread>
#include <utility>

#include "core/framework/multimodal/content_hash.h"
#include "core/kv_cache/transfer/lmcache/lmcache_client.h"
#include "core/util/hash_util.h"
#include "core/util/scope_guard.h"

namespace xllm::lmcache_client {
namespace {

// lmcache.v1.distributed.transfer_channel.impl.mooncake_te_impl exchanges
// this tagged msgspec map once. Only descriptors cross the control channel.
class Handshake final {
 public:
  std::string type;
  std::string advertise_url;
  std::string session_id;
  uint64_t buffer_base_ptr = 0;
  MSGPACK_DEFINE_MAP(type, advertise_url, session_id, buffer_base_ptr);
};

std::optional<Handshake> handshake(const Service& service,
                                   int port,
                                   void* base) {
  const std::string session = service.local_ip + ":" + std::to_string(port);
  const Handshake request{
      "InitReq", session, session, reinterpret_cast<uint64_t>(base)};
  msgpack::sbuffer encoded;
  msgpack::pack(encoded, request);
  std::unique_ptr<void, decltype(&zmq_ctx_term)> context(zmq_ctx_new(),
                                                         zmq_ctx_term);
  if (!context) {
    return std::nullopt;
  }
  std::unique_ptr<void, decltype(&zmq_close)> socket(
      zmq_socket(context.get(), ZMQ_REQ), zmq_close);
  const int linger = 0;
  const int timeout = 10000;
  const auto url = service.advertise_url.starts_with("tcp://")
                       ? service.advertise_url
                       : "tcp://" + service.advertise_url;
  std::array<char, 4096> buffer;
  if (!socket ||
      zmq_setsockopt(socket.get(), ZMQ_LINGER, &linger, sizeof(linger)) ||
      zmq_setsockopt(socket.get(), ZMQ_RCVTIMEO, &timeout, sizeof(timeout)) ||
      zmq_setsockopt(socket.get(), ZMQ_SNDTIMEO, &timeout, sizeof(timeout)) ||
      zmq_connect(socket.get(), url.c_str()) ||
      zmq_send(socket.get(), encoded.data(), encoded.size(), 0) < 0) {
    return std::nullopt;
  }
  const int n = zmq_recv(socket.get(), buffer.data(), buffer.size(), 0);
  if (n <= 0 || static_cast<size_t>(n) > buffer.size()) {
    return std::nullopt;
  }
  Handshake reply;
  try {
    msgpack::unpack(buffer.data(), n).get().convert(reply);
  } catch (const msgpack::unpack_error&) {
    return std::nullopt;
  } catch (const msgpack::type_error&) {
    return std::nullopt;
  }
  if (reply.type != "InitResp" || reply.session_id.empty() ||
      !reply.buffer_base_ptr) {
    return std::nullopt;
  }
  return reply;
}

char* map_pool(const Service& service) {
  const auto name = service.shm_name.starts_with('/') ? service.shm_name
                                                      : "/" + service.shm_name;
  const int fd = shm_open(name.c_str(), O_RDWR, 0);
  if (fd < 0) {
    return nullptr;
  }
  ScopeGuard close_fd([fd] { close(fd); });
  struct stat info{};
  if (fstat(fd, &info) || service.pool_size <= 0 ||
      info.st_size < service.pool_size) {
    return nullptr;
  }
  void* ptr = mmap(
      nullptr, service.pool_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  return ptr == MAP_FAILED ? nullptr : static_cast<char*>(ptr);
}

using Request = mooncake::TransferRequest;

class DeregisterDigests final {
 public:
  mooncake::TransferEngine* engine = nullptr;

  void operator()(XXH3Key* keys) const {
    CHECK_EQ(engine->unregisterLocalMemory(keys, false), 0)
        << "Cannot free registered LMCache key digests";
    std::free(keys);
  }
};

bool run_batch(mooncake::TransferEngine& engine,
               const std::vector<Request>& requests) {
  const auto batch = engine.allocateBatchID(requests.size());
  if (batch == mooncake::INVALID_BATCH_ID) {
    return false;
  }
  const auto submitted = engine.submitTransfer(batch, requests);
  if (!submitted.ok()) {
    LOG(ERROR) << "LMCache TE submit failed: " << submitted.ToString();
    engine.freeBatchID(batch);
    return false;
  }

  // A failed slice does not cancel the other DMA operations. Drain them all
  // before either the Host slots or the server's addresses can be reused.
  bool ok = true;
  for (size_t i = 0; i < requests.size(); ++i) {
    using State = mooncake::TransferStatusEnum;
    const auto poll = [&] {
      mooncake::TransferStatus status{};
      const auto result = engine.getTransferStatus(batch, i, status);
      CHECK(result.ok()) << "Lost an active LMCache TE request: "
                         << result.ToString();
      return status;
    };
    auto status = poll();
    while (status.s == State::WAITING || status.s == State::PENDING ||
           status.s == State::TIMEOUT) {
      if (status.s == State::TIMEOUT && ok) {
        LOG(ERROR) << "LMCache TE timeout on segment " << i;
        ok = false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
      status = poll();
    }
    // TE samples bytes before the slice counters. If the last slice
    // completed between those loads, read the now-final byte count from
    // the same task. Never resubmit a transfer or accept a short segment.
    if (status.s == State::COMPLETED &&
        status.transferred_bytes != requests[i].length) {
      const auto observed = status.transferred_bytes;
      status = poll();
      VLOG(1) << "[LMCache][TransferBytes] segment=" << i
              << ", observed=" << observed
              << ", final=" << status.transferred_bytes
              << ", expected=" << requests[i].length;
    }
    if (status.s != State::COMPLETED ||
        status.transferred_bytes != requests[i].length) {
      LOG(ERROR) << "LMCache TE segment " << i
                 << " state=" << static_cast<int>(status.s)
                 << ", bytes=" << status.transferred_bytes
                 << ", expected=" << requests[i].length;
      ok = false;
    }
  }
  const auto released = engine.freeBatchID(batch);
  if (!released.ok()) {
    LOG(ERROR) << "LMCache TE batch release failed: " << released.ToString();
  }
  return released.ok() && ok;
}

}  // namespace

bool Object::fits(uint64_t pool_size) const {
  if (offset < 0 || size <= 0 || static_cast<uint64_t>(offset) >= pool_size ||
      static_cast<uint64_t>(size) > pool_size - offset) {
    return false;
  }
  uint64_t bytes = entries.size() * XXH3_128BITS_HASH_VALUE_LEN;
  for (const auto& entry : entries) {
    for (const size_t size : entry.buffer.sizes) {
      bytes += size;
    }
  }
  return bytes == static_cast<uint64_t>(size);
}

struct TransferChannel::DigestBuffer {
  std::unique_ptr<XXH3Key[], DeregisterDigests> keys;
  size_t capacity = 0;
};

TransferChannel::TransferChannel(const KVStoreConnectionConfig& options)
    : protocol_(options.protocol), devices_(options.rdma_devices) {}

TransferChannel::~TransferChannel() {
  if (mapped_) {
    munmap(mapped_, size_);
  }
  if (segment_ != UINT64_MAX) {
    engine_->closeSegment(segment_);
  }
  for (auto* ptr : registered_) {
    engine_->unregisterLocalMemory(ptr);
  }
}

bool TransferChannel::connect(const Service& service,
                              const std::vector<StoreBufferRange>& memory) {
  if (service.local && !service.shm_name.empty()) {
    mapped_ = map_pool(service);
    if (!mapped_) {
      LOG(ERROR)
          << "Cannot map the advertised LMCache L1 pool. Check shared IPC.";
      return false;
    }
    size_ = service.pool_size;
    protocol_ = "shm";
    return true;
  }

  const auto ranges = unique_host_ranges(memory);
  if (!ranges || ranges->empty()) {
    return false;
  }
  // Install only the requested Host transport. An NPU build also contains
  // Ascend Direct for P/D, with a different initialization and memory model.
  engine_ = std::make_unique<mooncake::TransferEngine>();
  if (engine_->init(P2PHANDSHAKE, service.local_ip, "", 0, protocol_) != 0) {
    return false;
  }
  if (protocol_ == "rdma") {
    std::vector<std::string> devices =
        absl::StrSplit(devices_, ',', absl::SkipEmpty());
    auto topology = engine_->getLocalTopology();
    if (topology->discover(devices) || topology->getHcaList().empty()) {
      LOG(ERROR) << "Cannot discover the configured RDMA devices for LMCache";
      return false;
    }
  }
  if (!engine_->installTransport(protocol_, nullptr)) {
    return false;
  }
  if (protocol_ == "rdma") {
    // TE retains topology indices for disabled HCAs but builds a compact
    // context array. A mixed set can index past that array on first I/O.
    const auto local =
        engine_->getMetadata()->getSegmentDescByID(mooncake::LOCAL_SEGMENT_ID);
    if (!local || local->devices.size() !=
                      engine_->getLocalTopology()->getHcaList().size()) {
      LOG(ERROR) << "LMCache RDMA could not initialize all selected HCAs. "
                    "Set rdma_devices and a valid MC_GID_INDEX.";
      return false;
    }
  }
  for (const auto& range : *ranges) {
    if (engine_->registerLocalMemory(range.address, range.bytes)) {
      return false;
    }
    registered_.push_back(range.address);
  }
  const auto reply =
      handshake(service, engine_->getRpcPort(), registered_.front());
  if (!reply) {
    LOG(ERROR) << "LMCache mooncake_te handshake failed";
    return false;
  }
  segment_ = engine_->openSegment(reply->session_id);
  if (segment_ == UINT64_MAX) {
    return false;
  }
  const auto remote = engine_->getMetadata()->getSegmentDescByID(segment_);
  if (!remote || remote->protocol != protocol_) {
    LOG(ERROR) << "LMCache server and Worker TE protocols differ";
    return false;
  }
  base_ = reply->buffer_base_ptr;
  for (const auto& buffer : remote->buffers) {
    if (buffer.addr == base_ && buffer.length <= UINT64_MAX - base_) {
      size_ = buffer.length;
      break;
    }
  }
  if (!size_) {
    LOG(ERROR) << "Missing registered LMCache L1 buffer";
  }
  return size_ > 0;
}

TransferChannel::DigestBuffer TransferChannel::acquire_digests(size_t count) {
  DigestBuffer buffer;
  {
    std::lock_guard lock(digest_mutex_);
    if (!free_digests_.empty()) {
      buffer = std::move(free_digests_.back());
      free_digests_.pop_back();
    }
  }
  if (buffer.capacity >= count) {
    return buffer;
  }

  // TE changes the fork policy of the registered pages. Keep the digests
  // on whole pages, separate from other allocations in the process.
  const size_t page = getpagesize();
  const size_t bytes = (count * sizeof(XXH3Key) + page - 1) / page * page;
  auto* keys = static_cast<XXH3Key*>(std::aligned_alloc(page, bytes));
  if (!keys || engine_->registerLocalMemory(
                   keys, bytes, mooncake::kWildcardLocation, false, false)) {
    std::free(keys);
    return {};
  }
  return {{keys, DeregisterDigests{engine_.get()}}, bytes / sizeof(XXH3Key)};
}

bool TransferChannel::transfer(std::span<const Object> objects, bool write) {
  if (objects.empty()) {
    return true;
  }
  size_t count = 0;
  for (const auto& object : objects) {
    count += object.entries.size();
  }
  // Each in-flight Get or Put owns its digests until DMA and validation end.
  std::vector<XXH3Key> shm_digests;
  DigestBuffer registered;
  if (mapped_) {
    shm_digests.resize(count);
  } else {
    registered = acquire_digests(count);
    if (!registered.keys) {
      LOG(ERROR) << "LMCache TE could not register the key digests";
      return false;
    }
  }
  ScopeGuard recycle([&] {
    if (registered.keys) {
      std::lock_guard lock(digest_mutex_);
      free_digests_.push_back(std::move(registered));
    }
  });
  auto* digests = mapped_ ? shm_digests.data() : registered.keys.get();
  size_t index = 0;
  std::vector<Request> requests;
  // One descriptor per discontiguous Host segment, plus the xLLM key
  // digest. There is no intermediate tensor or serialized payload.
  for (const auto& object : objects) {
    if (!object.fits(size_)) {
      LOG(ERROR) << "Invalid LMCache object offset or length";
      return false;
    }
    uint64_t offset = object.offset;
    const auto append = [&](void* local, size_t bytes) {
      if (mapped_) {
        if (write) {
          std::memcpy(mapped_ + offset, local, bytes);
        } else {
          std::memcpy(local, mapped_ + offset, bytes);
        }
      } else {
        requests.push_back({write ? Request::WRITE : Request::READ,
                            local,
                            segment_,
                            base_ + offset,
                            bytes});
      }
      offset += bytes;
    };
    for (const auto& entry : object.entries) {
      auto& digest = digests[index++];
      if (write) {
        digest = hash_string(entry.key);
      }
      append(digest.data, sizeof(digest.data));
      auto owner = entry.local_read_indices.begin();
      for (size_t i = 0; i < entry.buffer.sizes.size(); ++i) {
        const size_t bytes = entry.buffer.sizes[i];
        if (!write) {
          if (owner == entry.local_read_indices.end() || *owner != i) {
            // This tensor row is shared with the Fabric peer that owns it.
            offset += bytes;
            continue;
          }
          ++owner;
        }
        append(entry.buffer.addresses[i], bytes);
      }
    }
  }
  if (!mapped_ && !run_batch(*engine_, requests)) {
    return false;
  }
  if (!write) {
    index = 0;
    for (const auto& object : objects) {
      for (const auto& entry : object.entries) {
        if (!(digests[index++] == hash_string(entry.key))) {
          LOG(ERROR) << "LMCache physical key mismatch";
          return false;
        }
      }
    }
  }
  return true;
}
}  // namespace xllm::lmcache_client
