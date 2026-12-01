// SPDX-License-Identifier: MIT
#pragma once
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "fabric_transfer/driver_memory.h"

// Driver VMM helpers for shared Host payload and controls. The caller supplies
// the symmetric signal workspace; TorchNPU's allocator shares caller-owned
// device tensors. The Host allocation uses the driver Fabric ABI.
// These helpers are the single implementation of the create, export, authorize,
// import, map and release sequence shared by every transfer context.
namespace xllm_kernel::fabric {
namespace drv = xllm_kernel::fabric_h2d::driver;

constexpr size_t kAliasGranularity = size_t{1} << 30;
constexpr size_t kDescriptorBytes = 152;
// Decimal 4 GB leaves room for the largest chunk in UINT32 ceiling division.
constexpr int64_t kMaxBlockBytes = 4'000'000'000;

inline void check_block_bytes(int64_t block_bytes) {
  TORCH_CHECK(
      block_bytes > 0 && block_bytes % 32 == 0 && block_bytes <= kMaxBlockBytes,
      "block_bytes must be a positive 32-byte multiple, at most 4 GB "
      "(4000000000 bytes)");
}

inline void check(aclError status, const char* operation) {
  TORCH_CHECK(
      status == ACL_SUCCESS, operation, " failed with ACL status ", status);
}

inline void check_driver(int status, const char* operation) {
  TORCH_CHECK(status == 0, operation, " failed with driver status ", status);
}

inline uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// REMOTE_MAP requires an explicit address, so every share reserves 1
// GiB-aligned virtual ranges from one process-wide window.
inline std::mutex& alias_mutex() {
  static std::mutex value;
  return value;
}

inline std::map<uintptr_t, size_t>& aliases() {
  static std::map<uintptr_t, size_t> value;
  return value;
}

inline void* reserve_window(size_t bytes, const char* operation) {
  std::lock_guard<std::mutex> lock(alias_mutex());
  uintptr_t candidate = 0x280040000000ULL;
  for (const auto& [address, length] : aliases()) {
    if (candidate + bytes <= address) break;
    candidate = (address + length + kAliasGranularity - 1) / kAliasGranularity *
                kAliasGranularity;
  }
  void* address = nullptr;
  check_driver(drv::halMemAddressReserve(&address,
                                         bytes,
                                         0,
                                         reinterpret_cast<void*>(candidate),
                                         drv::kRemoteMapping),
               operation);
  aliases().emplace(reinterpret_cast<uintptr_t>(address), bytes);
  return address;
}

inline int free_window(void* address) {
  std::lock_guard<std::mutex> lock(alias_mutex());
  const int status = drv::halMemAddressFree(address);
  if (status == 0) aliases().erase(reinterpret_cast<uintptr_t>(address));
  return status;
}

// Physical size rounded to the page granularity of these properties.
inline uint64_t physical_bytes(const drv::PhysicalProperties& properties,
                               uint64_t bytes,
                               const char* operation) {
  size_t granularity = 0;
  check_driver(
      drv::halMemGetAllocationGranularity(&properties, 0, &granularity),
      operation);
  TORCH_CHECK(granularity > 0, "allocation granularity is zero");
  return align_up(bytes, granularity);
}

inline void* create_physical(const drv::PhysicalProperties& properties,
                             uint64_t bytes,
                             const char* operation) {
  void* physical = nullptr;
  check_driver(drv::halMemCreate(&physical, bytes, &properties, 0), operation);
  return physical;
}

inline void* import_physical(const drv::FabricHandle& handle,
                             uint32_t logical_device,
                             const char* operation) {
  void* physical = nullptr;
  check_driver(drv::halMemImportFromShareableHandleV2(
                   drv::kFabricHandle,
                   const_cast<drv::FabricHandle*>(&handle),
                   logical_device,
                   &physical),
               operation);
  return physical;
}

inline void map_physical(void* address,
                         uint64_t bytes,
                         void* physical,
                         const char* operation) {
  check_driver(drv::halMemMap(address, bytes, 0, physical, 0), operation);
}

inline void unmap_physical(void* address, const char* operation) {
  check_driver(drv::halMemUnmap(address), operation);
}

inline void release_physical(void* physical) noexcept {
  if (physical) drv::halMemRelease(physical);
}

// Export the physical pages as a Fabric handle and translate it into the u64
// form that authorizes importer PIDs.
inline drv::FabricHandle publish_physical(void* physical,
                                          uint32_t* server,
                                          uint64_t* shareable,
                                          const char* operation) {
  drv::FabricHandle handle{};
  check_driver(drv::halMemExportToShareableHandleV2(
                   physical, drv::kFabricHandle, 0, &handle),
               operation);
  check_driver(drv::halMemTransShareableHandle(
                   drv::kFabricHandle, &handle, server, shareable),
               operation);
  return handle;
}

inline void authorize_share(uint64_t shareable,
                            const at::Tensor& pids,
                            const char* operation) {
  TORCH_CHECK(pids.device().is_cpu() && pids.scalar_type() == at::kInt &&
                  pids.dim() == 1 && pids.is_contiguous() && pids.numel() > 0,
              "pids must be a contiguous CPU INT32 vector");
  std::vector<int32_t> owned(pids.const_data_ptr<int32_t>(),
                             pids.const_data_ptr<int32_t>() + pids.numel());
  check_driver(
      drv::halMemSetPidToShareableHandle(
          shareable, owned.data(), static_cast<uint32_t>(owned.size())),
      operation);
}

// One published share: the 128-byte Fabric handle plus the geometry every
// importer must agree with.
struct ShareDescriptor {
  drv::FabricHandle handle{};
  uint64_t allocation_bytes = 0;
  uint64_t reservation_bytes = 0;
  uint64_t rank = 0;
};
static_assert(sizeof(ShareDescriptor) == kDescriptorBytes);

inline at::Tensor pack_descriptor(const ShareDescriptor& descriptor) {
  auto result =
      at::empty({static_cast<int64_t>(kDescriptorBytes)},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  std::memcpy(result.data_ptr(), &descriptor, sizeof(descriptor));
  return result;
}

inline const ShareDescriptor* read_descriptor(const at::Tensor& tensor,
                                              const char* what) {
  TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kByte &&
                  tensor.is_contiguous() &&
                  tensor.numel() == static_cast<int64_t>(kDescriptorBytes),
              what,
              " must be a CPU UINT8 tensor of ",
              kDescriptorBytes,
              " bytes");
  return static_cast<const ShareDescriptor*>(tensor.const_data_ptr());
}

}  // namespace xllm_kernel::fabric
