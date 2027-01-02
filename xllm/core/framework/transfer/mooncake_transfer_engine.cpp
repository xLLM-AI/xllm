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

#include "core/framework/transfer/mooncake_transfer_engine.h"

#if defined(USE_NPU)
#include <acl/acl_rt.h>
#endif

#include <brpc/controller.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

#include "core/common/metrics.h"
#include "core/framework/transfer/mooncake_session_service.h"
#include "core/util/net.h"
#include "core/util/scope_guard.h"

namespace xllm {
using namespace mooncake;
namespace {

// A fresh RPC thread can select the default device in PyTorch without
// binding its ACL context. Mooncake needs that context for both operations.
bool bind_page_context(const torch::Device& device) {
#if defined(USE_NPU)
  return !device.is_privateuseone() ||
         aclrtSetDevice(device.index()) == ACL_SUCCESS;
#else
  return true;
#endif
}

bool close_remote_session(MooncakeTransferEngineCore* core,
                          const std::string& control_endpoint) {
  const auto channel = core->get_or_create_channel(control_endpoint);
  if (channel == nullptr) {
    LOG(ERROR) << "create_rpc_channel failed for control_endpoint="
               << control_endpoint;
    return false;
  }

  proto::SessionInfo session_info;
  session_info.set_addr(core->addr());
  proto::Status response;
  brpc::Controller cntl;
  proto::MooncakeTransferEngineService_Stub stub(channel.get());
  stub.CloseSession(&cntl, &session_info, &response, nullptr);
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << "CloseSession failed, " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool multiply_overflows(uint64_t lhs, uint64_t rhs) {
  return lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs;
}

void record_transfer(MooncakeTransferEngine::MoveOpcode move_opcode,
                     uint64_t total_bytes,
                     const Timer& transfer_timer) {
  const int64_t latency_microseconds = static_cast<int64_t>(
      transfer_timer.elapsed_seconds() * static_cast<double>(1000000));
  if (move_opcode == MooncakeTransferEngine::MoveOpcode::READ) {
    COUNTER_INC(mooncake_transfer_completed_total_read);
    COUNTER_ADD(mooncake_transfer_bytes_total_read, total_bytes);
    HISTOGRAM_OBSERVE(mooncake_transfer_latency_microseconds_read,
                      latency_microseconds);
  } else {
    COUNTER_INC(mooncake_transfer_completed_total_write);
    COUNTER_ADD(mooncake_transfer_bytes_total_write, total_bytes);
    HISTOGRAM_OBSERVE(mooncake_transfer_latency_microseconds_write,
                      latency_microseconds);
  }
}

bool wait_batch(TransferEngine* engine, BatchID batch_id) {
  while (true) {
    TransferStatus status;
    mooncake::Status result = engine->getBatchTransferStatus(batch_id, status);
    if (!result.ok()) {
      LOG(ERROR) << "getBatchTransferStatus not ok";
      return false;
    }
    if (status.s == TransferStatusEnum::COMPLETED) {
      return true;
    }
    if (status.s == TransferStatusEnum::FAILED) {
      LOG(ERROR) << "getBatchTransferStatus failed";
      return false;
    }
    if (status.s == TransferStatusEnum::TIMEOUT) {
      LOG(ERROR) << "Sync data transfer timeout";
      return false;
    }
  }
}

}  // namespace

MooncakeTransferEngineCore& MooncakeTransferEngineCore::get_instance() {
  static MooncakeTransferEngineCore instance;
  return instance;
}

MooncakeTransferEngineCore::MooncakeTransferEngineCore(
    std::unique_ptr<TransferEngine> engine)
    : engine_(std::move(engine)) {}

MooncakeTransferEngineCore::~MooncakeTransferEngineCore() { shutdown(); }

void MooncakeTransferEngineCore::shutdown() {
  if (initialized_) {
    server_.Stop(0);
    server_.Join();
  }
  server_.ClearServices();
  service_.reset();
  channels_.clear();
  handles_.clear();
  // Destroy registrations in the backend before releasing their memory leases.
  engine_.reset();
  memory_registrations_.clear();
  failed_deregistrations_.clear();
  initialized_ = false;
}

bool MooncakeTransferEngineCore::initialize(uint16_t listen_port,
                                            const torch::Device& device) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (initialized_) {
    LOG(INFO) << "MooncakeTransferEngineCore already initialized, reusing";
    return true;
  }

  listen_port_ = listen_port;
  host_ip_ = net::get_local_ip_addr();

  engine_ = std::make_unique<TransferEngine>(true);

  registration_device_ = device;
  Device dev(device);
  dev.set_device();
  dev.init_device_context();

  std::string hostname = host_ip_ + ":" + std::to_string(listen_port_);

  if (engine_->init("P2PHANDSHAKE", hostname, "", 0)) {
    LOG(ERROR) << "engine init failed, hostname=" << hostname;
    return false;
  }

  LOG(INFO) << "[Mooncake] transfer engine init success, "
            << "handshake_endpoint=" << hostname;

  if (service_ == nullptr) {
    service_ = std::make_shared<MooncakeTransferEngineService>(*this);
  }
  if (server_.AddService(service_.get(), brpc::SERVER_DOESNT_OWN_SERVICE) !=
      0) {
    LOG(ERROR) << "Failed to add service to server";
    return false;
  }

  brpc::ServerOptions options;
  if (server_.Start(listen_port_, &options) != 0) {
    LOG(ERROR) << "Fail to start Brpc rpc server on port " << listen_port_;
    return false;
  }

  rpc_port_ = engine_->getRpcPort();
  addr_ = host_ip_ + ":" + std::to_string(rpc_port_);

  initialized_ = true;
  LOG(INFO) << "[Mooncake] ready, handshake_endpoint=" << hostname
            << ", data_endpoint=" << addr_;

  return true;
}

bool MooncakeTransferEngineCore::open_session(
    const std::string& control_endpoint,
    const std::string& remote_addr,
    bool increment_existing) {
  std::lock_guard<std::mutex> lock(mutex_);

  LOG(INFO) << "open_session, control_endpoint=" << control_endpoint
            << ", remote_addr=" << remote_addr;

  auto it = handles_.find(remote_addr);
  if (it != handles_.end()) {
    if (!increment_existing) {
      LOG(INFO) << "Session already exists for " << remote_addr;
      return true;
    }
    // Reuse the existing session until the last caller releases it.
    it->second.ref_count++;
    LOG(INFO) << "Reusing existing session for " << remote_addr
              << ", ref_count=" << it->second.ref_count;
    return true;
  }

  if (!control_endpoint.empty()) {
    const auto channel = get_or_create_channel_locked(control_endpoint);
    if (channel == nullptr) {
      LOG(ERROR) << "create_rpc_channel failed";
      return false;
    }

    proto::SessionInfo request;
    request.set_addr(addr_);
    proto::Status response;
    brpc::Controller cntl;
    proto::MooncakeTransferEngineService_Stub stub(channel.get());
    stub.OpenSession(&cntl, &request, &response, nullptr);
    if (cntl.Failed() || !response.ok()) {
      LOG(ERROR) << "OpenSession failed, rpc_error=" << cntl.ErrorText()
                 << ", peer_ok=" << response.ok();
      return false;
    }

    LOG(INFO) << "OpenSession RPC to " << remote_addr
              << ", local_addr=" << addr_;
  }

  return acquire_session_locked(remote_addr);
}

bool MooncakeTransferEngineCore::acquire_session_locked(
    const std::string& remote_addr) {
  auto it = handles_.find(remote_addr);
  if (it != handles_.end()) {
    ++it->second.ref_count;
    return true;
  }
  if (engine_ == nullptr) {
    LOG(ERROR) << "Mooncake engine is not initialized.";
    return false;
  }
  const Transport::SegmentHandle handle = engine_->openSegment(remote_addr);
  if (handle == static_cast<Transport::SegmentHandle>(-1)) {
    LOG(ERROR) << "Fail to connect to " << remote_addr;
    return false;
  }
  handles_[remote_addr] = SessionInfo{handle, 1};
  return true;
}

bool MooncakeTransferEngineCore::close_session(
    const std::string& control_endpoint,
    const std::string& remote_addr) {
  std::unique_lock<std::mutex> lock(mutex_);

  LOG(INFO) << "close_session, control_endpoint=" << control_endpoint
            << ", remote_addr=" << remote_addr;

  auto it = handles_.find(remote_addr);
  if (!control_endpoint.empty()) {
    if (it != handles_.end()) {
      it->second.ref_count--;
      LOG(INFO) << "Decremented ref_count for " << remote_addr
                << ", ref_count=" << it->second.ref_count;
      if (it->second.ref_count > 0) {
        return true;
      }
      Transport::SegmentHandle handle = it->second.handle;
      if (handle != static_cast<Transport::SegmentHandle>(-1)) {
        engine_->closeSegment(handle);
      }
      handles_.erase(it);
    }
    // close_remote_session() obtains the core mutex through
    // get_or_create_channel(). Release it after updating local state to avoid
    // recursively locking the same non-recursive mutex.
    lock.unlock();
    return close_remote_session(this, control_endpoint);
  }

  if (it == handles_.end()) {
    return true;
  }

  it->second.ref_count--;
  LOG(INFO) << "Decremented ref_count for " << remote_addr
            << ", ref_count=" << it->second.ref_count;

  if (it->second.ref_count > 0) {
    return true;
  }

  SegmentHandle handle = it->second.handle;
  if (handle != static_cast<SegmentHandle>(-1)) {
    engine_->closeSegment(handle);
  }
  handles_.erase(it);

  LOG(INFO) << "Closed session for " << remote_addr;

  return true;
}

SegmentHandle MooncakeTransferEngineCore::get_handle(
    const std::string& remote_addr) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = handles_.find(remote_addr);
  if (it == handles_.end()) {
    return static_cast<SegmentHandle>(-1);
  }
  return it->second.handle;
}

SegmentHandle MooncakeTransferEngineCore::retain_session(
    const std::string& remote_addr) {
  std::lock_guard lock(mutex_);
  const auto it = handles_.find(remote_addr);
  if (it == handles_.end()) {
    return static_cast<SegmentHandle>(-1);
  }
  ++it->second.ref_count;
  return it->second.handle;
}

bool MooncakeTransferEngineCore::register_memory(
    void* base,
    size_t bytes,
    std::shared_ptr<void> lifetime) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (base == nullptr || bytes == 0 || engine_ == nullptr) {
    LOG(ERROR) << "Cannot register an empty region or an uninitialized engine";
    return false;
  }
  const auto existing = memory_registrations_.find(base);
  if (existing != memory_registrations_.end()) {
    if (existing->second.page_users != 0) {
      return false;
    }
    if (existing->second.bytes != bytes) {
      LOG(ERROR) << "Registered region size changed, addr=" << base
                 << ", existing=" << existing->second.bytes
                 << ", requested=" << bytes;
      return false;
    }
    if (existing->second.lifetime == nullptr) {
      existing->second.lifetime = std::move(lifetime);
    }
    return true;
  }
  const int32_t result =
      engine_->registerLocalMemory(base,
                                   bytes,
                                   kWildcardLocation,
                                   /*remote_accessible=*/true,
                                   /*update_metadata=*/true);
  if (result != 0) {
    LOG(ERROR) << "registerLocalMemory failed, addr=" << base
               << ", len=" << bytes << ", ret=" << result;
    return false;
  }
  memory_registrations_.emplace(base,
                                MemoryRegistration{bytes, std::move(lifetime)});
  return true;
}

std::shared_ptr<void> MooncakeTransferEngineCore::register_pages(
    void* base,
    size_t page_size,
    std::vector<uint64_t> page_offsets,
    std::shared_ptr<void> lifetime) {
  if (!base || !page_size || page_offsets.empty() || !lifetime) {
    return nullptr;
  }
  std::sort(page_offsets.begin(), page_offsets.end());
  page_offsets.erase(std::unique(page_offsets.begin(), page_offsets.end()),
                     page_offsets.end());
  const uintptr_t start = reinterpret_cast<uintptr_t>(base);
  std::vector<void*> pages;
  pages.reserve(page_offsets.size());
  std::vector<BufferEntry> missing;
  missing.reserve(page_offsets.size());

  std::unique_lock lock(mutex_);
  if (!engine_) {
    return nullptr;
  }
  for (uint64_t offset : page_offsets) {
    if (offset % page_size != 0 || offset > UINTPTR_MAX - start ||
        page_size > UINTPTR_MAX - start - offset) {
      return nullptr;
    }
    void* page = reinterpret_cast<void*>(start + offset);
    const auto it = memory_registrations_.find(page);
    if (it == memory_registrations_.end()) {
      missing.emplace_back(BufferEntry{page, page_size});
    } else if (it->second.bytes != page_size || it->second.page_users == 0) {
      return nullptr;
    }
    pages.emplace_back(page);
  }

  if (!missing.empty()) {
    const torch::DeviceGuard device_guard(registration_device_);
    if (!bind_page_context(registration_device_) ||
        engine_->registerLocalMemoryBatch(missing, kWildcardLocation) != 0) {
      LOG(ERROR) << "Failed to register Mooncake transfer pages";
      return nullptr;
    }
    for (const auto& page : missing) {
      memory_registrations_.emplace(page.addr,
                                    MemoryRegistration{page_size, nullptr});
    }
  }
  for (void* page : pages) {
    ++memory_registrations_.at(page).page_users;
  }
  lock.unlock();
  return std::shared_ptr<void>(
      base,
      [this, pages = std::move(pages), lifetime = std::move(lifetime)](
          void* /*base*/) mutable {
        release_pages(std::move(pages), std::move(lifetime));
      });
}

void MooncakeTransferEngineCore::release_pages(std::vector<void*> pages,
                                               std::shared_ptr<void> lifetime) {
  std::lock_guard lock(mutex_);
  std::erase_if(pages, [this](void* page) {
    auto it = memory_registrations_.find(page);
    if (it == memory_registrations_.end() || it->second.page_users == 0 ||
        --it->second.page_users != 0) {
      return true;
    }
    memory_registrations_.erase(it);
    return false;
  });
  if (pages.empty()) {
    return;
  }
  const torch::DeviceGuard device_guard(registration_device_);
  if (!bind_page_context(registration_device_) ||
      engine_->unregisterLocalMemoryBatch(pages) != 0) {
    // A partial failure does not identify which registrations are still live.
    // Keep their backing until shutdown has destroyed the transport.
    LOG(ERROR) << "Cannot confirm Mooncake page deregistration";
    failed_deregistrations_.emplace_back(std::move(lifetime));
  }
}

bool MooncakeTransferEngineCore::is_memory_registered(void* base,
                                                      size_t bytes) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto existing = memory_registrations_.find(base);
  return existing != memory_registrations_.end() &&
         existing->second.bytes == bytes;
}

bool MooncakeTransferEngineCore::unregister_memory(void* base) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto existing = memory_registrations_.find(base);
  if (existing == memory_registrations_.end()) {
    return true;
  }
  if (existing->second.page_users != 0) {
    return false;
  }
  const int32_t result = engine_->unregisterLocalMemory(base);
  if (result != 0) {
    LOG(ERROR) << "unregisterLocalMemory failed, addr=" << base
               << ", ret=" << result;
    return false;
  }
  memory_registrations_.erase(existing);
  return true;
}

void MooncakeTransferEngineCore::register_rpc_service(
    std::shared_ptr<google::protobuf::Service> service) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (service_ == nullptr) {
    service_ = std::make_shared<MooncakeTransferEngineService>(*this);
  }
  service_->register_rpc_service(std::move(service));
}

std::shared_ptr<brpc::Channel>
MooncakeTransferEngineCore::get_or_create_channel(
    const std::string& control_endpoint) {
  std::lock_guard<std::mutex> lock(mutex_);
  return get_or_create_channel_locked(control_endpoint);
}

std::shared_ptr<brpc::Channel>
MooncakeTransferEngineCore::get_or_create_channel_locked(
    const std::string& control_endpoint) {
  const auto existing = channels_.find(control_endpoint);
  if (existing != channels_.end()) {
    return existing->second;
  }
  auto channel = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms = -1;
  if (channel->Init(control_endpoint.c_str(), "", &options) != 0) {
    LOG(ERROR) << "Fail to initialize channel for " << control_endpoint;
    return nullptr;
  }
  channels_.emplace(control_endpoint, channel);
  return channel;
}

MooncakeTransferEngine::MooncakeTransferEngine(const uint16_t listen_port,
                                               const torch::Device& device)
    : MooncakeTransferEngine(listen_port,
                             device,
                             MooncakeTransferEngineCore::get_instance()) {}

MooncakeTransferEngine::MooncakeTransferEngine(uint16_t listen_port,
                                               const torch::Device& device,
                                               MooncakeTransferEngineCore& core)
    : listen_port_(listen_port), device_(device), core_(core) {}

std::string MooncakeTransferEngine::initialize() {
  if (!core_.initialize(listen_port_, device_)) {
    LOG(ERROR) << "Failed to initialize MooncakeTransferEngineCore";
    return "";
  }
  return core_.addr();
}

bool MooncakeTransferEngine::register_memory(std::vector<void*> addrs,
                                             std::vector<size_t> lens,
                                             std::vector<uint64_t> buf_bytes,
                                             std::shared_ptr<void> lifetime) {
  if (addrs.size() != lens.size() || addrs.size() != buf_bytes.size()) {
    LOG(ERROR) << "register_memory input size mismatch, addrs=" << addrs.size()
               << ", lens=" << lens.size()
               << ", buf_bytes=" << buf_bytes.size();
    return false;
  }

  for (size_t i = 0; i < addrs.size(); ++i) {
    if (!core_.register_memory(addrs[i], lens[i], lifetime)) {
      return false;
    }
  }

  buf_bytes_.insert(buf_bytes_.end(), buf_bytes.begin(), buf_bytes.end());
  LOG(INFO) << "register_memory success, total_buf_num=" << buf_bytes_.size();

  return true;
}

bool MooncakeTransferEngine::unregister_memory(void* base) {
  return core_.unregister_memory(base);
}

bool MooncakeTransferEngine::open_session(const std::string& control_endpoint,
                                          const std::string& remote_addr) {
  if (!core_.open_session(control_endpoint, remote_addr)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(session_mutex_);
  ++session_ref_counts_[remote_addr];
  return true;
}

bool MooncakeTransferEngine::close_session(const std::string& control_endpoint,
                                           const std::string& remote_addr) {
  {
    std::lock_guard<std::mutex> lock(session_mutex_);
    const auto it = session_ref_counts_.find(remote_addr);
    if (it == session_ref_counts_.end()) {
      return true;
    }
    if (--it->second == 0) {
      session_ref_counts_.erase(it);
    }
  }
  if (core_.close_session(control_endpoint, remote_addr)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(session_mutex_);
  ++session_ref_counts_[remote_addr];
  return false;
}

namespace {

// Merge the source and destination block ids into a single block when both are
// consecutive.
void merge_block_ids(const std::vector<uint64_t>& src_blocks,
                     const std::vector<uint64_t>& dst_blocks,
                     std::vector<uint64_t>& merged_src_blocks,
                     std::vector<uint64_t>& merged_dst_blocks,
                     std::vector<uint64_t>& block_lengths) {
  size_t block_num = src_blocks.size();
  if (block_num == 0) {
    return;
  }

  std::vector<uint64_t> indices(block_num);
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(
      indices.begin(), indices.end(), [&src_blocks](uint64_t i, uint64_t j) {
        return src_blocks[i] < src_blocks[j];
      });

  std::vector<uint64_t> sorted_src_blocks;
  std::vector<uint64_t> sorted_dst_blocks;
  sorted_src_blocks.reserve(block_num);
  sorted_dst_blocks.reserve(block_num);
  for (uint64_t id : indices) {
    sorted_src_blocks.emplace_back(src_blocks[id]);
    sorted_dst_blocks.emplace_back(dst_blocks[id]);
  }

  uint64_t current_src_id = sorted_src_blocks[0];
  uint64_t current_dst_id = sorted_dst_blocks[0];
  uint64_t current_length = 1;
  merged_src_blocks.reserve(block_num);
  merged_dst_blocks.reserve(block_num);
  block_lengths.reserve(block_num);
  for (size_t i = 1; i < sorted_src_blocks.size(); ++i) {
    if (sorted_src_blocks[i] == sorted_src_blocks[i - 1] + 1 &&
        sorted_dst_blocks[i] == sorted_dst_blocks[i - 1] + 1) {
      current_length++;
    } else {
      merged_src_blocks.emplace_back(current_src_id);
      merged_dst_blocks.emplace_back(current_dst_id);
      block_lengths.emplace_back(current_length);
      current_src_id = sorted_src_blocks[i];
      current_dst_id = sorted_dst_blocks[i];
      current_length = 1;
    }
  }
  merged_src_blocks.emplace_back(current_src_id);
  merged_dst_blocks.emplace_back(current_dst_id);
  block_lengths.emplace_back(current_length);
}

}  // namespace

bool MooncakeTransferEngine::move_memory_blocks(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_blocks,
    const std::vector<uint64_t>& dst_blocks,
    const std::vector<int64_t>& buf_ids,
    MoveOpcode move_opcode) {
  if (src_blocks.size() != dst_blocks.size()) {
    LOG(ERROR) << "src_blocks size must equal dst_blocks size, src="
               << src_blocks.size() << ", dst=" << dst_blocks.size();
    return false;
  }

  std::vector<int64_t> active_buf_ids = buf_ids;
  if (active_buf_ids.empty()) {
    active_buf_ids.resize(buf_bytes_.size());
    std::iota(active_buf_ids.begin(), active_buf_ids.end(), 0);
  }

  std::vector<BufferTransferMapping> mappings;
  mappings.reserve(active_buf_ids.size());
  for (int64_t buf_id : active_buf_ids) {
    BufferTransferMapping mapping;
    mapping.buf_id = buf_id;
    if (move_opcode == MoveOpcode::WRITE) {
      mapping.local_ids = src_blocks;
      mapping.remote_ids = dst_blocks;
    } else {
      mapping.local_ids = dst_blocks;
      mapping.remote_ids = src_blocks;
    }
    mappings.emplace_back(std::move(mapping));
  }
  return move_memory_groups(remote_addr, mappings, move_opcode);
}

bool MooncakeTransferEngine::move_memory_groups(
    const std::string& remote_addr,
    const std::vector<BufferTransferMapping>& mappings,
    MoveOpcode move_opcode) {
  std::vector<ByteRegion> regions;
  for (const BufferTransferMapping& mapping : mappings) {
    if (mapping.local_ids.size() != mapping.remote_ids.size()) {
      LOG(ERROR) << "local_ids size must equal remote_ids size, buf_id="
                 << mapping.buf_id << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return false;
    }
    const int64_t buf_id = mapping.buf_id;
    if (buf_id < 0 || static_cast<size_t>(buf_id) >= buf_bytes_.size()) {
      LOG(ERROR) << "buf_id out of range, buf_id=" << buf_id
                 << ", buf_cnt=" << buf_bytes_.size();
      return false;
    }

    const uint64_t block_bytes = buf_bytes_[static_cast<size_t>(buf_id)];
    std::vector<uint64_t> merged_local_ids;
    std::vector<uint64_t> merged_remote_ids;
    std::vector<uint64_t> block_lengths;
    merge_block_ids(mapping.local_ids,
                    mapping.remote_ids,
                    merged_local_ids,
                    merged_remote_ids,
                    block_lengths);
    for (size_t i = 0; i < merged_local_ids.size(); ++i) {
      uint64_t local_block_id = merged_local_ids[i];
      uint64_t remote_block_id = merged_remote_ids[i];
      uint64_t block_length = block_lengths[i];
      if (multiply_overflows(local_block_id, block_bytes) ||
          multiply_overflows(remote_block_id, block_bytes) ||
          multiply_overflows(block_length, block_bytes)) {
        LOG(ERROR) << "MoonCake block wrapper offset overflow, buf_id="
                   << buf_id;
        return false;
      }
      ByteRegion region;
      region.local_buffer_id = static_cast<uint64_t>(buf_id);
      region.local_offset = local_block_id * block_bytes;
      region.remote_buffer_id =
          mapping.remote_buf_id_.value_or(region.local_buffer_id);
      region.remote_offset = remote_block_id * block_bytes;
      region.length = block_length * block_bytes;
      regions.emplace_back(std::move(region));
    }
  }

  return move_memory_regions(remote_addr, regions, move_opcode);
}

bool MooncakeTransferEngine::move_memory_regions(
    const std::string& remote_addr,
    const std::vector<ByteRegion>& regions,
    MoveOpcode move_opcode) {
  if (regions.empty()) {
    return true;
  }

  SegmentHandle remote_handle = core_.get_handle(remote_addr);
  if (remote_handle == static_cast<SegmentHandle>(-1)) {
    LOG(ERROR) << "remote addr does not exist: " << remote_addr;
    return false;
  }

  TransferEngine* engine = core_.engine();
  std::shared_ptr<TransferMetadata::SegmentDesc> remote_segment_desc =
      engine->getMetadata()->getSegmentDescByID(remote_handle);
  if (!remote_segment_desc) {
    LOG(ERROR) << "remote_segment_desc is null";
    return false;
  }
  std::shared_ptr<TransferMetadata::SegmentDesc> local_segment_desc =
      engine->getMetadata()->getSegmentDescByID(LOCAL_SEGMENT_ID);
  if (!local_segment_desc) {
    LOG(ERROR) << "local_segment_desc is null";
    return false;
  }

  TransferRequest::OpCode opcode = TransferRequest::READ;
  if (move_opcode == MoveOpcode::WRITE) {
    opcode = TransferRequest::WRITE;
  }

  std::vector<TransferRequest> entries;
  entries.reserve(regions.size());
  uint64_t total_bytes = 0;
  for (const ByteRegion& region : regions) {
    if (region.local_buffer_id >= local_segment_desc->buffers.size() ||
        region.remote_buffer_id >= remote_segment_desc->buffers.size()) {
      LOG(ERROR) << "MoonCake region buffer id out of range, local_id="
                 << region.local_buffer_id
                 << ", remote_id=" << region.remote_buffer_id
                 << ", local_count=" << local_segment_desc->buffers.size()
                 << ", remote_count=" << remote_segment_desc->buffers.size();
      return false;
    }
    if (region.length == 0) {
      LOG(ERROR) << "MoonCake region length must be positive.";
      return false;
    }

    const auto& local_buffer =
        local_segment_desc->buffers[region.local_buffer_id];
    const auto& remote_buffer =
        remote_segment_desc->buffers[region.remote_buffer_id];
    if (region.local_offset > local_buffer.length ||
        region.length > local_buffer.length - region.local_offset ||
        region.remote_offset > remote_buffer.length ||
        region.length > remote_buffer.length - region.remote_offset) {
      LOG(ERROR) << "MoonCake byte region is outside registered memory, "
                 << "local_buf=" << region.local_buffer_id
                 << ", local_offset=" << region.local_offset
                 << ", remote_buf=" << region.remote_buffer_id
                 << ", remote_offset=" << region.remote_offset
                 << ", length=" << region.length;
      return false;
    }
    if (region.length > std::numeric_limits<uint64_t>::max() - total_bytes) {
      LOG(ERROR) << "MoonCake transfer byte count overflow";
      return false;
    }
    total_bytes += region.length;

    TransferRequest entry;
    entry.opcode = opcode;
    entry.length = region.length;
    entry.source = reinterpret_cast<void*>(
        reinterpret_cast<char*>(local_buffer.addr) + region.local_offset);
    entry.target_id = remote_handle;
    entry.target_offset = remote_buffer.addr + region.remote_offset;
    entry.advise_retry_cnt = 0;
    entries.emplace_back(std::move(entry));
  }

  constexpr size_t kMaxRegionsPerBatch = 4096;
  Timer transfer_timer;
  for (size_t begin = 0; begin < entries.size(); begin += kMaxRegionsPerBatch) {
    const size_t end = std::min(begin + kMaxRegionsPerBatch, entries.size());
    std::vector<TransferRequest> batch_entries(entries.begin() + begin,
                                               entries.begin() + end);
    const BatchID batch_id = engine->allocateBatchID(batch_entries.size());
    mooncake::Status submit_status =
        engine->submitTransfer(batch_id, batch_entries);
    if (!submit_status.ok()) {
      LOG(ERROR) << "submit byte regions failed";
      COUNTER_INC(mooncake_transfer_failed_total);
      engine->freeBatchID(batch_id);
      return false;
    }
    const bool transfer_success = wait_batch(engine, batch_id);
    const mooncake::Status free_status = engine->freeBatchID(batch_id);
    // Deferred cleanup invalidates the handle but preserves completed copies.
    if (!transfer_success ||
        (!free_status.ok() && !free_status.IsBatchCleanupDeferred())) {
      LOG(ERROR) << "MoonCake byte-region batch failed, cleanup_status="
                 << free_status.ToString();
      COUNTER_INC(mooncake_transfer_failed_total);
      return false;
    }
  }

  record_transfer(move_opcode, total_bytes, transfer_timer);
  return true;
}

bool MooncakeTransferEngine::move_page_ranges(
    const std::string& remote_addr,
    uint64_t local_base,
    uint64_t remote_base,
    const std::vector<ByteRegion>& regions,
    MoveOpcode move_opcode) {
  if (regions.empty()) {
    return true;
  }
  const SegmentHandle handle = core_.retain_session(remote_addr);
  if (handle == static_cast<SegmentHandle>(-1)) {
    return false;
  }
  ScopeGuard release([&] { core_.close_session("", remote_addr); });
  TransferEngine* engine = core_.engine();
  const auto metadata = engine->getMetadata();
  if (!metadata) {
    LOG(ERROR) << "Page transfers require registered segment metadata";
    return false;
  }
  // The link can predate either registration. Refresh even when a previous
  // mapping happened to occupy the same address (its RDMA key can change).
  const auto remote =
      metadata->getSegmentDescByID(handle, /*force_update=*/true);
  const auto local = metadata->getSegmentDescByID(LOCAL_SEGMENT_ID);
  if (!local || !remote) {
    return false;
  }

  std::vector<size_t> local_offsets;
  std::vector<size_t> remote_offsets;
  std::vector<size_t> lengths;
  local_offsets.reserve(regions.size());
  remote_offsets.reserve(regions.size());
  lengths.reserve(regions.size());
  uint64_t total_bytes = 0;
  size_t local_capacity = 0;
  size_t remote_capacity = 0;
  for (const auto& region : regions) {
    if (region.length == 0 || region.length > UINT64_MAX - total_bytes ||
        region.local_offset > UINT64_MAX - local_base ||
        region.remote_offset > UINT64_MAX - remote_base ||
        region.length > UINT64_MAX - local_base - region.local_offset ||
        region.length > UINT64_MAX - remote_base - region.remote_offset ||
        local->buffer_range_index.findCovering(local_base + region.local_offset,
                                               region.length) < 0 ||
        remote->buffer_range_index.findCovering(
            remote_base + region.remote_offset, region.length) < 0) {
      LOG(ERROR) << "Mooncake page range is outside registered memory";
      return false;
    }
    local_offsets.emplace_back(region.local_offset);
    remote_offsets.emplace_back(region.remote_offset);
    total_bytes += region.length;
    lengths.emplace_back(region.length);
    local_capacity =
        std::max(local_capacity, local_offsets.back() + lengths.back());
    remote_capacity =
        std::max(remote_capacity, remote_offsets.back() + lengths.back());
  }

  // Scatter drains all submitted fragments, including on timeout or partial
  // submission failure. A batch status alone can fail with DMA still in flight.
  Timer transfer_timer;
  const auto result = engine->transferScatter({{
      .opcode = move_opcode == MoveOpcode::READ ? TransferRequest::READ
                                                : TransferRequest::WRITE,
      .remote_segment = remote_addr,
      .remote_base_offset = remote_base,
      .remote_size = remote_capacity,
      .local_buffer = reinterpret_cast<void*>(local_base),
      .local_capacity = local_capacity,
      .local_offsets = local_offsets,
      .remote_offsets = remote_offsets,
      .lengths = lengths,
      .on_fragment_complete = {},
  }});
  if (result.ok()) {
    record_transfer(move_opcode, total_bytes, transfer_timer);
  } else {
    COUNTER_INC(mooncake_transfer_failed_total);
    LOG(ERROR) << "Mooncake page transfer failed: " << result.ToString();
  }
  return result.ok();
}

bool MooncakeTransferEngine::move_memory_by_global_offsets(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_offsets,
    const std::vector<uint64_t>& dst_offsets,
    size_t transfer_size,
    MoveOpcode move_opcode) {
  if (src_offsets.size() != dst_offsets.size() || transfer_size == 0) {
    LOG(ERROR) << "Invalid byte-region mapping, source=" << src_offsets.size()
               << ", destination=" << dst_offsets.size()
               << ", length=" << transfer_size;
    return false;
  }
  std::vector<ByteRegion> regions;
  regions.reserve(src_offsets.size());
  for (size_t index = 0; index < src_offsets.size(); ++index) {
    ByteRegion region;
    region.local_buffer_id = 0;
    region.remote_buffer_id = 0;
    region.length = static_cast<uint64_t>(transfer_size);
    if (move_opcode == MoveOpcode::WRITE) {
      region.local_offset = src_offsets[index];
      region.remote_offset = dst_offsets[index];
    } else {
      region.local_offset = dst_offsets[index];
      region.remote_offset = src_offsets[index];
    }
    regions.emplace_back(std::move(region));
  }
  return move_memory_regions(remote_addr, regions, move_opcode);
}

bool MooncakeTransferEngine::pull_memory_blocks(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_blocks,
    const std::vector<uint64_t>& dst_blocks,
    const std::vector<int64_t>& buf_ids) {
  bool ret = move_memory_blocks(
      remote_addr, src_blocks, dst_blocks, buf_ids, MoveOpcode::READ);
  if (!ret) {
    LOG(ERROR) << "Pull memory blocks failed, ret = " << ret;
    return false;
  }

  return true;
}

bool MooncakeTransferEngine::push_memory_blocks(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_blocks,
    const std::vector<uint64_t>& dst_blocks,
    const std::vector<int64_t>& buf_ids) {
  bool ret = move_memory_blocks(
      remote_addr, src_blocks, dst_blocks, buf_ids, MoveOpcode::WRITE);
  if (!ret) {
    LOG(ERROR) << "Push memory blocks failed, ret = " << ret;
    return false;
  }

  return true;
}

}  // namespace xllm
