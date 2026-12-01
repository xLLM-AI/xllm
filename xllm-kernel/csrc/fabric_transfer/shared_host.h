// SPDX-License-Identifier: MIT
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <string>

#include "fabric_transfer/memory.h"

namespace xllm_kernel::fabric_transfer {
// A2's driver cannot import a Fabric Host allocation. All ranks instead map
// the same Linux pages and register their own device alias. The descriptor is
// valid within one PID namespace and UID; the owner retains the memfd until
// every importer has attached. No Host payload is copied or staged on rank 0.
class SharedHost {
 public:
  explicit SharedHost(int32_t device) : device_id_(device) {}

  struct Descriptor {
    uint64_t magic = 0x52454458484f5354ULL;
    int32_t pid = 0;
    int32_t fd = -1;
  };

  void create(uint64_t bytes) {
    fd_ = memfd_create("xllm-fabric-host", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    TORCH_CHECK(fd_ >= 0, "memfd_create failed: ", std::strerror(errno));
    TORCH_CHECK(ftruncate(fd_, bytes) == 0,
                "ftruncate Host storage failed: ",
                std::strerror(errno));
    TORCH_CHECK(
        fcntl(fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) == 0,
        "sealing Host storage failed: ",
        std::strerror(errno));
    descriptor_.pid = getpid();
    descriptor_.fd = fd_;
    map(bytes);
  }

  Descriptor descriptor() const { return descriptor_; }

  void attach(const Descriptor& descriptor, uint64_t bytes) {
    TORCH_CHECK(descriptor.magic == Descriptor{}.magic && descriptor.pid > 0 &&
                    descriptor.fd >= 0,
                "invalid A2 shared Host descriptor");
    descriptor_ = descriptor;
    const auto path = "/proc/" + std::to_string(descriptor.pid) + "/fd/" +
                      std::to_string(descriptor.fd);
    fd_ = open(path.c_str(), O_RDWR | O_CLOEXEC);
    TORCH_CHECK(
        fd_ >= 0, "opening shared Host storage failed: ", std::strerror(errno));
    struct stat info{};
    TORCH_CHECK(fstat(fd_, &info) == 0 && S_ISREG(info.st_mode) &&
                    static_cast<uint64_t>(info.st_size) == bytes,
                "shared Host storage size differs from descriptor");
    map(bytes);
  }

  void register_device() {
    if (device_) return;
    xllm_kernel::fabric::check(
        aclrtHostRegister(host_, bytes_, ACL_HOST_REGISTER_MAPPED, &device_),
        "aclrtHostRegister(shared Host)");
    TORCH_CHECK(device_, "shared Host registration returned a null alias");
  }

  void* host() const { return host_; }
  void* device() const { return device_; }

  void close() {
    if (device_) {
      xllm_kernel::fabric::check(aclrtHostUnregister(host_),
                                 "aclrtHostUnregister(shared Host)");
      device_ = nullptr;
    }
    if (host_) {
      TORCH_CHECK(munmap(host_, bytes_) == 0,
                  "unmapping shared Host failed: ",
                  std::strerror(errno));
      host_ = nullptr;
    }
    if (fd_ >= 0) {
      const int fd = fd_;
      fd_ = -1;
      TORCH_CHECK(::close(fd) == 0,
                  "closing shared Host failed: ",
                  std::strerror(errno));
    }
  }

  ~SharedHost() {
    const c10::OptionalDeviceGuard guard(
        c10::Device(c10::DeviceType::PrivateUse1, device_id_));
    if (device_ && aclrtHostUnregister(host_) != ACL_SUCCESS) {
      TORCH_WARN("shared Host automatic unregister failed");
      return;
    }
    if (host_) munmap(host_, bytes_);
    if (fd_ >= 0) ::close(fd_);
  }

 private:
  void map(uint64_t bytes) {
    bytes_ = bytes;
    void* address =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    TORCH_CHECK(address != MAP_FAILED,
                "mapping shared Host failed: ",
                std::strerror(errno));
    host_ = address;
    // Keep every mapped page resident before the SDK installs device PTEs.
    TORCH_CHECK(mlock(host_, bytes_) == 0,
                "locking shared Host failed: ",
                std::strerror(errno));
  }

  int32_t device_id_;
  Descriptor descriptor_{};
  int fd_ = -1;
  void* host_ = nullptr;
  void* device_ = nullptr;
  uint64_t bytes_ = 0;
};
}  // namespace xllm_kernel::fabric_transfer
