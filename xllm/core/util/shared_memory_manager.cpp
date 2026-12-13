/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/util/shared_memory_manager.h"

#include <fcntl.h>
#include <glog/logging.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <limits>
#include <new>

namespace xllm {
namespace {

constexpr char kGenerationLockName[] = "/xllm_shm_generation_lock_v2";
constexpr uint64_t kSharedMemoryMagic = 0x584C4C4D53484D32ULL;
constexpr uint32_t kSharedMemoryLayoutVersion = 2;

class alignas(64) SharedMemoryLayoutHeader final {
 public:
  uint64_t magic = kSharedMemoryMagic;
  uint32_t version = kSharedMemoryLayoutVersion;
  uint32_t header_size = sizeof(SharedMemoryLayoutHeader);
  uint64_t payload_size = 0;
};

static_assert(sizeof(SharedMemoryLayoutHeader) == 64);

}  // namespace

SharedMemoryManager::SharedMemoryManager(const std::string& name, size_t size)
    : shm_name_(name) {
  CHECK_GT(size, 0) << "Shared memory payload size must be positive.";
  CHECK_LE(size,
           static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
               sizeof(SharedMemoryLayoutHeader))
      << "Shared memory mapping size overflow.";
  size_ = static_cast<int64_t>(size);
  mapping_size_ = size_ + sizeof(SharedMemoryLayoutHeader);

  // One persistent lock serializes open and unlink for all segment names.
  lock_fd_ = shm_open(kGenerationLockName, O_CREAT | O_RDWR, 0666);
  PCHECK(lock_fd_ != -1) << "shm_open lock failed";
  PCHECK(flock(lock_fd_, LOCK_EX) == 0) << "flock generation lock failed";

  fd_ = shm_open(name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0666);
  const bool created_exclusively = fd_ != -1;
  if (created_exclusively) {
    PCHECK(flock(fd_, LOCK_EX) == 0) << "flock(LOCK_EX) failed";
    PCHECK(ftruncate(fd_, mapping_size_) == 0) << "ftruncate failed";
    is_creator_ = true;
  } else {
    PCHECK(errno == EEXIST) << "shm_open create failed";
    fd_ = shm_open(name.c_str(), O_RDWR, /*mode=*/0666);
    PCHECK(fd_ != -1) << "shm_open failed";
    struct stat st;
    PCHECK(fstat(fd_, &st) == 0) << "fstat failed";
    if (st.st_size != static_cast<off_t>(mapping_size_)) {
      close(fd_);
      LOG(FATAL) << "incompatible shared memory layout for " << name
                 << ": expected mapped size " << mapping_size_ << ", got "
                 << st.st_size
                 << ". Stop all old xLLM processes and remove the stale SHM "
                    "object before upgrading.";
    }
    is_creator_ = (flock(fd_, LOCK_EX | LOCK_NB) == 0);
    if (!is_creator_) {
      PCHECK(errno == EWOULDBLOCK || errno == EAGAIN)
          << "flock(LOCK_EX) failed";
      PCHECK(flock(fd_, LOCK_SH) == 0) << "flock(LOCK_SH) failed";
    }
  }

  addr_ =
      mmap(nullptr, mapping_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  PCHECK(addr_ != MAP_FAILED) << "mmap failed";
  auto* header = static_cast<SharedMemoryLayoutHeader*>(addr_);
  payload_addr_ = static_cast<char*>(addr_) + sizeof(SharedMemoryLayoutHeader);

  if (created_exclusively) {
    new (header) SharedMemoryLayoutHeader();
    header->payload_size = static_cast<uint64_t>(size_);
  } else {
    CHECK_EQ(header->magic, kSharedMemoryMagic)
        << "incompatible shared memory layout magic for " << name;
    CHECK_EQ(header->version, kSharedMemoryLayoutVersion)
        << "incompatible shared memory layout version for " << name;
    CHECK_EQ(header->header_size, sizeof(SharedMemoryLayoutHeader))
        << "incompatible shared memory layout header size for " << name;
    CHECK_EQ(header->payload_size, static_cast<uint64_t>(size_))
        << "incompatible shared memory payload size for " << name;
  }

  if (is_creator_) {
    std::memset(payload_addr_, 0, size_);
    PCHECK(flock(fd_, LOCK_SH) == 0) << "flock(LOCK_SH) failed";
  }
  PCHECK(flock(lock_fd_, LOCK_UN) == 0) << "flock generation unlock failed";
}

SharedMemoryManager::~SharedMemoryManager() {
  munmap(addr_, mapping_size_);

  if (flock(lock_fd_, LOCK_EX) == -1) {
    PLOG(ERROR) << "flock generation lock failed while releasing " << shm_name_;
    close(fd_);
    close(lock_fd_);
    return;
  }

  if (flock(fd_, LOCK_UN) == -1) {
    PLOG(ERROR) << "flock(LOCK_UN) failed while releasing " << shm_name_;
  } else if (flock(fd_, LOCK_EX | LOCK_NB) == 0) {
    shm_unlink(shm_name_.c_str());
  } else if (errno != EWOULDBLOCK && errno != EAGAIN) {
    PLOG(ERROR) << "flock(LOCK_EX) failed while releasing " << shm_name_;
  }

  close(fd_);
  if (flock(lock_fd_, LOCK_UN) == -1) {
    PLOG(ERROR) << "flock generation unlock failed while releasing "
                << shm_name_;
  }
  close(lock_fd_);
}

}  // namespace xllm
