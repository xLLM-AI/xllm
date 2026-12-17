// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#pragma once

#include <cstdint>

// Two 88 KiB tiles and up to 2816 int32 slots occupy 187 KiB of UB.
constexpr uint32_t kCacheTileBytes = 88 * 1024;

struct ReshapePagedCacheTiling {
  uint32_t tokens;
  uint32_t capacity;
  uint32_t page_size;
  uint32_t tile_rows;
  uint32_t key_bytes;
  uint32_t value_bytes;
  uint32_t key_stride;
  uint32_t value_stride;
};
