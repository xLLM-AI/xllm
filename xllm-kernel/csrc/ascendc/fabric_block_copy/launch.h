// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

// Direct kernel entry points. These transfers are runtime services: their
// contexts own the Fabric addresses and publish plans from the CPU, so the
// launches take plain addresses and geometry instead of ACLNN tensor schemas.
namespace xllm_kernel::fabric_transfer {
constexpr uint32_t kA3Lanes = 48;

// Host payload <-> caller-owned HBM block copy, one plan per call.
struct CopyLaunch {
  uint32_t lanes = 0;
  void* stream = nullptr;
  void* control = nullptr;  // device alias of the published Host control slot
  void* source = nullptr;   // Host payload for H2D, HBM blocks for D2H
  void* output = nullptr;   // HBM blocks for H2D, Host payload for D2H
  uint32_t block_bytes = 0;
  uint32_t chunk_bytes = 0;
};
void launch_h2d(const CopyLaunch& args);
void launch_d2h(const CopyLaunch& args);

}  // namespace xllm_kernel::fabric_transfer
