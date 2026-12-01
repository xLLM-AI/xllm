// SPDX-License-Identifier: MIT
#include "fabric_transfer/device_pool.h"

#include <c10/core/DeviceGuard.h>

#include <cstring>
#include <limits>
#include <string>

#include "fabric_transfer/memory.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace xllm_kernel::fabric_h2d {
using xllm_kernel::fabric::check_block_bytes;
namespace allocator = c10_npu::NPUCachingAllocator;

namespace {
struct DeviceShareHeader {
  uint64_t offset;
  uint64_t bytes;
  uint64_t block_bytes;
};
static_assert(sizeof(DeviceShareHeader) == 24);

DeviceShareHeader read_header(const at::Tensor& descriptor) {
  TORCH_CHECK(descriptor.device().is_cpu() &&
                  descriptor.scalar_type() == at::kByte &&
                  descriptor.is_contiguous() && descriptor.dim() == 1 &&
                  descriptor.numel() > sizeof(DeviceShareHeader),
              "device pool descriptor must be a CPU UINT8 vector with a header "
              "and IPC handle");
  DeviceShareHeader header;
  std::memcpy(&header, descriptor.const_data_ptr(), sizeof(header));
  return header;
}
}  // namespace

struct DevicePool::PeerMappings {
  explicit PeerMappings(c10::Device device) : device(device) {}
  ~PeerMappings() {
    const c10::OptionalDeviceGuard guard(device);
    imports.clear();
  }
  c10::Device device;
  at::Tensor descriptor;
  at::Tensor address_table;
  std::vector<std::shared_ptr<void>> imports;
  xllm_kernel::fabric_transfer::PeerAddresses addresses{};
  int64_t rank = -1, world = 0;
};

DevicePool::DevicePool(const at::Tensor& tensor, int64_t block_bytes)
    : block_bytes_(block_bytes) {
  check_block_bytes(block_bytes);
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                  tensor.is_contiguous() && tensor.numel() > 0 &&
                  !tensor.requires_grad(),
              "device pool requires a nonempty contiguous NPU tensor without "
              "gradients");
  TORCH_CHECK(at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND,
              "device pool tensor must use ND storage");
  TORCH_CHECK(tensor.numel() <=
                  std::numeric_limits<int64_t>::max() / tensor.element_size(),
              "device pool bytes must fit int64");
  const int64_t bytes = tensor.numel() * tensor.element_size();
  TORCH_CHECK(bytes % block_bytes == 0,
              "device tensor bytes must contain whole blocks");
  // A separate TensorImpl retains storage even if the caller changes metadata.
  buffer_ = tensor.detach().view(at::kByte).reshape(
      {bytes / block_bytes, block_bytes});
  block_num_ = bytes / block_bytes;
}

at::Tensor DevicePool::tensor() const {
  return buffer_.view({block_num_, block_bytes_});
}

DevicePool::~DevicePool() = default;

at::Tensor DevicePool::descriptor() {
  const c10::OptionalDeviceGuard guard(buffer_.device());
  if (peers_) return peers_->descriptor.clone();
  auto peers = std::make_unique<PeerMappings>(buffer_.device());
  // Export the allocator block, then add the tensor view's offset. TorchNPU
  // owns the shared-handle cache and supports expandable physical segments.
  void* storage = buffer_.storage().data_ptr().get();
  const auto share = allocator::shareIpcHandle(storage);
  const DeviceShareHeader header{static_cast<uint64_t>(share.offset) +
                                     reinterpret_cast<uintptr_t>(base()) -
                                     reinterpret_cast<uintptr_t>(storage),
                                 static_cast<uint64_t>(bytes()),
                                 static_cast<uint64_t>(block_bytes_)};
  peers->descriptor =
      at::empty({static_cast<int64_t>(sizeof(header) + share.handle.size())},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  auto* data = peers->descriptor.data_ptr<uint8_t>();
  std::memcpy(data, &header, sizeof(header));
  std::memcpy(data + sizeof(header), share.handle.data(), share.handle.size());
  peers_ = std::move(peers);
  return peers_->descriptor.clone();
}

void DevicePool::attach(const std::vector<at::Tensor>& descriptors,
                        int64_t rank) {
  TORCH_CHECK(peers_,
              "export the device pool descriptor before attaching peers");
  const int64_t world = descriptors.size();
  TORCH_CHECK(world >= 2 && world <= 16,
              "device pool world_size must be in 2..16");
  TORCH_CHECK(rank >= 0 && rank < world,
              "rank must belong to the attached peer group");
  TORCH_CHECK(peers_->world == 0, "device pool peers are already attached");
  std::vector<DeviceShareHeader> headers;
  for (const auto& descriptor : descriptors) {
    const auto header = read_header(descriptor);
    TORCH_CHECK(header.bytes == static_cast<uint64_t>(bytes()) &&
                    header.block_bytes == static_cast<uint64_t>(block_bytes_),
                "device pool block geometry differs between ranks");
    headers.push_back(header);
  }
  TORCH_CHECK(at::equal(descriptors[rank], peers_->descriptor),
              "the local descriptor must occupy this rank's row");
  const c10::OptionalDeviceGuard guard(buffer_.device());
  for (int64_t peer = 0; peer < world; ++peer) {
    if (peer == rank) {
      peers_->addresses.values[peer] = reinterpret_cast<uintptr_t>(base());
      continue;
    }
    const auto& descriptor = descriptors[peer];
    const auto* data = descriptor.const_data_ptr<uint8_t>();
    std::string handle(
        reinterpret_cast<const char*>(data + sizeof(DeviceShareHeader)),
        descriptor.numel() - sizeof(DeviceShareHeader));
    auto imported = allocator::getIpcDevPtr(std::move(handle));
    peers_->addresses.values[peer] =
        reinterpret_cast<uintptr_t>(imported.get()) + headers[peer].offset;
    peers_->imports.push_back(std::move(imported));
  }
  // Mapping addresses are fixed until close. Publish the local control table
  // once, outside capture, rather than carrying all addresses in every launch.
  auto addresses =
      at::empty({16}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  std::memcpy(
      addresses.data_ptr(), &peers_->addresses, sizeof(peers_->addresses));
  peers_->address_table = at::empty({16}, buffer_.options().dtype(at::kLong));
  peers_->address_table.copy_(addresses);
  c10_npu::getCurrentNPUStream(device()).synchronize();
  peers_->rank = rank;
  peers_->world = world;
}

void* DevicePool::peer_addresses(int64_t rank, int64_t world) const {
  TORCH_CHECK(
      peers_ && peers_->world == world && peers_->rank == rank,
      "device pool must be attached with the collective's rank and world_size");
  return peers_->address_table.data_ptr();
}

c10::Dict<std::string, int64_t> DevicePool::memory_info() const {
  c10::Dict<std::string, int64_t> info;
  info.insert("bytes", bytes());
  info.insert("block_bytes", block_bytes_);
  info.insert("block_num", block_num_);
  info.insert("device", device());
  info.insert("address", reinterpret_cast<int64_t>(base()));
  info.insert("attached", peers_ && peers_->world > 0 ? 1 : 0);
  if (peers_) {
    info.insert("descriptor_bytes", peers_->descriptor.numel());
    info.insert("rank", peers_->rank);
    info.insert("world_size", peers_->world);
  }
  return info;
}

void DevicePool::close() { peers_.reset(); }
}  // namespace xllm_kernel::fabric_h2d
