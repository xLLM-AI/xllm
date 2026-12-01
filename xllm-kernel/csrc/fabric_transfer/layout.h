// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

// Control layout shared by the Host-published plans and the kernels that read
// them: one 32-byte header whose first UINT64 is the published pair count,
// followed by two UINT64 block IDs per pair, loaded in tiles of 32 pairs.
namespace xllm_kernel::fabric_transfer {
struct Pair {
  uint64_t source;
  uint64_t destination;
};
constexpr uint32_t kHeaderBytes = 32;
constexpr uint32_t kPairsPerTile = 32;
// One 32-byte completion signal per (source rank, lane).
constexpr uint32_t kSignalBytes = 32;
}  // namespace xllm_kernel::fabric_transfer
