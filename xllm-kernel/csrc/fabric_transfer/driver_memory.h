// SPDX-License-Identifier: MIT
#pragma once
#include <sys/types.h>

#include <cstddef>
#include <cstdint>

// Memory-only declarations of the public Ascend driver ABI used by CANN 9.
// Reference: hicann/driver c59a24f4b592474bbb4942c16927bea79ec91f06,
// pkg_inc/ascend_hal_base.h and ascend_hal_define.h. Many runtime installations
// ship libascend_hal.so without these development headers.
namespace xllm_kernel::fabric_h2d::driver {
struct PhysicalProperties {
  uint32_t side;
  uint32_t device;
  uint32_t module;
  uint32_t page_type;
  uint32_t memory_type;
  uint64_t reserved;
};
struct FabricHandle {
  uint8_t bytes[128];
};
static_assert(sizeof(PhysicalProperties) == 32);

constexpr uint32_t kHostNuma = 2;
constexpr uint32_t kHugePage = 1;
constexpr uint32_t kGiantPage = 2;
constexpr uint32_t kP2PDDR = 3;
constexpr int kFabricHandle = 1;
constexpr uint64_t kRemoteMapping = uint64_t{1} << 9;

extern "C" {
pid_t drvDeviceGetBareTgid();
int halMemCreate(void** handle,
                 size_t bytes,
                 const PhysicalProperties* properties,
                 uint64_t flags);
int halMemRelease(void* handle);
int halMemGetAllocationGranularity(const PhysicalProperties* properties,
                                   int option,
                                   size_t* bytes);
int halMemAddressReserve(void** address,
                         size_t bytes,
                         size_t alignment,
                         void* expected,
                         uint64_t flags);
int halMemAddressFree(void* address);
int halMemMap(void* address,
              size_t bytes,
              size_t offset,
              void* handle,
              uint64_t flags);
int halMemUnmap(void* address);
int halMemExportToShareableHandleV2(void* handle,
                                    int type,
                                    uint64_t flags,
                                    FabricHandle* exported);
int halMemTransShareableHandle(int type,
                               FabricHandle* exported,
                               uint32_t* server,
                               uint64_t* shareable);
int halMemSetPidToShareableHandle(uint64_t shareable,
                                  int* pids,
                                  uint32_t count);
int halMemImportFromShareableHandleV2(int type,
                                      FabricHandle* exported,
                                      uint32_t device,
                                      void** handle);
}
}  // namespace xllm_kernel::fabric_h2d::driver
