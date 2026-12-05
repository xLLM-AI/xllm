// SPDX-License-Identifier: MIT
#pragma once

#include <ATen/ATen.h>
#include <torch/custom_class.h>

#include <memory>
#include <string>
#include <vector>

#include "launch.h"

namespace xllm_kernel::fabric_transfer {

enum class CopyDirection { H2D, D2H };
enum class HostAllocation { Sdk, HugeTlb };
struct FabricMemory;
struct ControlRegion;
struct ControlArena;

class DevicePool final : public torch::CustomClassHolder {
 public:
  DevicePool(const at::Tensor& tensor, int64_t block_bytes);
  at::Tensor tensor() const;
  int64_t block_bytes() const { return block_bytes_; }
  int64_t block_num() const { return block_num_; }
  int64_t device() const { return buffer_.device().index(); }
  void* base() const { return buffer_.data_ptr(); }
  c10::Dict<std::string, int64_t> memory_info() const;

 private:
  at::Tensor buffer_;
  int64_t block_bytes_, block_num_;
};

// One local worker creates the segment. Every worker attaches a separate
// mapping to register with its own device.
class SharedHostStorage final : public torch::CustomClassHolder {
 public:
  explicit SharedHostStorage(int64_t bytes);
  ~SharedHostStorage() override;
  int64_t handle() const { return id_; }

 private:
  int id_;
  void* address_;
};

class HostPool final : public torch::CustomClassHolder {
 public:
  HostPool(int64_t device,
           int64_t block_bytes,
           int64_t block_num,
           int64_t numa_node,
           int64_t page_bytes,
           const std::string& allocation,
           int64_t shared_handle = -1);
  ~HostPool() override;
  at::Tensor tensor() const;
  int64_t block_bytes() const { return block_bytes_; }
  int64_t block_num() const { return block_num_; }
  int64_t device() const { return device_; }
  c10::Dict<std::string, int64_t> memory_info() const;
  void close();

  uint32_t copy_lanes() const { return copy_lanes_; }
  void* device_base() const;
  void require_open() const;
  ControlRegion* allocate_controls(uint64_t bytes);
  void release_controls(ControlRegion* region);

 private:
  int64_t block_bytes_, block_num_;
  HostAllocation allocation_;
  int32_t device_ = 0;
  uint32_t copy_lanes_ = kA3Lanes;
  std::shared_ptr<FabricMemory> memory_;
  std::vector<std::unique_ptr<ControlArena>> controls_;
};

class Transfer final : public torch::CustomClassHolder {
 public:
  Transfer(c10::intrusive_ptr<HostPool> host_pool,
           c10::intrusive_ptr<DevicePool> device_pool,
           int64_t slots_per_direction,
           int64_t max_pairs,
           int64_t chunk_bytes);
  ~Transfer() override;
  void set_h2d_pairs(const at::Tensor& pairs, int64_t slot);
  void set_d2h_pairs(const at::Tensor& pairs, int64_t slot);
  CopyLaunch copy_launch(const at::Tensor& buffer,
                         int64_t slot,
                         CopyDirection direction,
                         void* stream) const;
  c10::Dict<std::string, int64_t> memory_info() const;
  void close();

 private:
  void set_pairs(const at::Tensor& pairs, int64_t slot, bool to_host);
  uint64_t control_offset(int64_t slot, bool to_host) const;
  void require_open() const;
  c10::intrusive_ptr<HostPool> host_;
  c10::intrusive_ptr<DevicePool> device_;
  int64_t slots_, max_pairs_, chunk_bytes_;
  uint64_t stride_ = 0;
  ControlRegion* controls_ = nullptr;
};

}  // namespace xllm_kernel::fabric_transfer
