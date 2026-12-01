// SPDX-License-Identifier: MIT
#pragma once
#include <ATen/ATen.h>
#include <torch/custom_class.h>

#include <memory>
#include <vector>

#include "fabric_transfer/launch.h"

namespace xllm_kernel::fabric_h2d {

// Caller-owned storage. Peer registration is optional and never allocates
// payload.
class DevicePool : public torch::CustomClassHolder {
 public:
  DevicePool(const at::Tensor& tensor, int64_t block_bytes);
  ~DevicePool();
  at::Tensor tensor() const;
  int64_t block_bytes() const { return block_bytes_; }
  int64_t block_num() const { return block_num_; }
  int64_t bytes() const { return block_num_ * block_bytes_; }
  int64_t device() const { return buffer_.device().index(); }
  void* base() const { return buffer_.data_ptr(); }

  at::Tensor descriptor();
  void attach(const std::vector<at::Tensor>& descriptors, int64_t rank);
  c10::Dict<std::string, int64_t> memory_info() const;
  void* peer_addresses(int64_t rank, int64_t world) const;
  void close();

 private:
  struct PeerMappings;
  at::Tensor buffer_;
  int64_t block_bytes_, block_num_;
  std::unique_ptr<PeerMappings> peers_;
};
}  // namespace xllm_kernel::fabric_h2d
