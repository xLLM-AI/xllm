// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#pragma once

#include <cstdint>

struct PpMatmulEinsumTiling {
  uint32_t heads;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t tile_k;
  uint32_t m_tiles;
  uint32_t n_tiles;
  uint32_t k_tiles;
  uint32_t total_tiles;
  uint32_t swizzle;
  uint32_t token_stride;
  uint32_t head_stride;
};
