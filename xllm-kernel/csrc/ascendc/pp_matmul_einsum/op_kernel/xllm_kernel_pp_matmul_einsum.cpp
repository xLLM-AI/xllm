/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
// Modifications copyright 2026 The xLLM Authors.

#include "kernel_operator.h"
#include "pp_matmul_einsum/pp_matmul_einsum_tiling.h"

namespace {
using namespace AscendC;
using Local = LocalTensor<bfloat16_t>;
using Global = GlobalTensor<bfloat16_t>;

constexpr uint32_t kL1Bank = 131072;  // BF16 elements shared by A and B.
constexpr uint32_t kL0Bank = 16384;   // BF16 elements in each of L0A and L0B.

struct Tile {
  uint32_t head;
  uint32_t m;
  uint32_t n;
  uint32_t rows;
  uint32_t cols;
};

__aicore__ inline uint32_t minimum(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

__aicore__ inline uint32_t round_up(uint32_t x) { return (x + 15) / 16 * 16; }

__aicore__ inline bool use_vector(uint32_t rows) {
#if __NPU_ARCH__ == 3510
  return false;
#else
  return rows == 1;
#endif
}

__aicore__ inline void load_matrix(Local dst,
                                   Global src,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint32_t stride) {
  if (stride <= UINT16_MAX) {
    DataCopy(
        dst, src, Nd2NzParams(1, rows, cols, 0, stride, round_up(rows), 1, 0));
  } else {
    // ND-to-NZ has a 16-bit source pitch. Large head counts can exceed it.
    for (uint32_t i = 0; i < rows; ++i) {
      DataCopy(dst[i * 16],
               src[uint64_t{i} * stride],
               Nd2NzParams(1, 1, cols, 0, 0, round_up(rows), 0, 0));
    }
  }
}

template <bool ByN, bool Strided>
class Projection final {
 public:
  __aicore__ inline Projection(GM_ADDR x,
                               GM_ADDR weight,
                               GM_ADDR output,
                               const PpMatmulEinsumTiling& data)
      : d_(data) {
    x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    weight_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
  }

  __aicore__ inline void run() {
    SetFlag<HardEvent::FIX_M>(0);
    for (uint32_t i = 0; i < 2; ++i) {
      SetFlag<HardEvent::M_MTE1>(i);
      SetFlag<HardEvent::MTE1_MTE2>(i);
      SetFlag<HardEvent::MTE1_MTE2>(i + 2);
    }

    const uint32_t core = GetBlockIdx();
    const uint32_t step = GetBlockNum();
    // Rotate the reduction order by core, including for the next output tile.
    const uint32_t first_k = core % d_.k_tiles;
    uint32_t bank = 0;
    Tile tile = get_tile(core);
    bool reuse_weight = false;
    prefetch(tile, first_k, bank, reuse_weight);
    for (uint64_t index = core; index < d_.total_tiles; index += step) {
      const bool has_next = index + step < d_.total_tiles;
      Tile next = tile;
      uint32_t k = first_k;
      for (uint32_t i = 0; i < d_.k_tiles; ++i) {
        const uint32_t next_k = k + 1 == d_.k_tiles ? 0 : k + 1;
        if (i + 1 < d_.k_tiles) {
          prefetch(tile, next_k, bank ^ 1, reuse_weight);
        } else if (has_next) {
          next = get_tile(index + step);
          // Two K tiles leave the whole weight panel in the same L1 banks.
          reuse_weight =
              d_.k_tiles == 2 && next.head == tile.head && next.n == tile.n;
          prefetch(next, first_k, bank ^ 1, reuse_weight);
        }
        multiply(tile, k_size(k), bank, i == 0);
        bank ^= 1;
        k = next_k;
      }
      store(tile);
      tile = next;
    }

    for (uint32_t i = 0; i < 2; ++i) {
      WaitFlag<HardEvent::M_MTE1>(i);
      WaitFlag<HardEvent::MTE1_MTE2>(i);
      WaitFlag<HardEvent::MTE1_MTE2>(i + 2);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    PipeBarrier<PIPE_ALL>();
  }

 private:
  __aicore__ inline Tile get_tile(uint32_t index) const {
    // Visit alternating strips in opposite directions, including a short tail.
    const uint32_t fast = ByN ? d_.n_tiles : d_.m_tiles;
    const uint32_t slow = ByN ? d_.m_tiles : d_.n_tiles;
    const uint32_t tiles = fast * slow;
    uint32_t head = index / tiles;
    uint32_t offset = index % tiles;
    // Process one wave of heads at a time. Each core keeps its head across
    // successive token tiles, except in the final partial wave.
    const uint32_t cores = GetBlockNum();
    if (tiles > 1 && d_.heads >= cores) {
      const uint32_t first = head / cores * cores;
      const uint32_t count = minimum(cores, d_.heads - first);
      const uint32_t local = index - first * tiles;
      head = first + local % count;
      offset = local / count;
    }
    const uint32_t span = minimum(d_.swizzle, fast) * slow;
    const uint32_t strip = offset / span;
    const uint32_t base = strip * d_.swizzle;
    const uint32_t width = minimum(fast - base, d_.swizzle);
    const uint32_t u = base + (offset % span) % width;
    const uint32_t v = (offset % span) / width;
    const uint32_t other = strip % 2 ? slow - 1 - v : v;
    const uint32_t m = (ByN ? other : u) * d_.tile_m;
    const uint32_t n = (ByN ? u : other) * d_.tile_n;
    return {
        head, m, n, minimum(d_.m - m, d_.tile_m), minimum(d_.n - n, d_.tile_n)};
  }

  __aicore__ inline uint32_t k_size(uint32_t k) const {
    return minimum(d_.k - k * d_.tile_k, d_.tile_k);
  }

  __aicore__ inline void prefetch(const Tile& tile,
                                  uint32_t k,
                                  uint32_t bank,
                                  bool reuse_weight) {
    const uint32_t pitch = Strided ? d_.token_stride : d_.heads * d_.k;
    const uint32_t head_stride = Strided ? d_.head_stride : d_.k;
    const uint32_t start = k * d_.tile_k;
    const uint32_t size = k_size(k);
    const uint64_t x_offset =
        uint64_t{tile.m} * pitch + uint64_t{tile.head} * head_stride + start;
    const uint64_t w_offset =
        (uint64_t{tile.head} * d_.k + start) * d_.n + tile.n;
    const uint32_t base = bank * kL1Bank;
    WaitFlag<HardEvent::MTE1_MTE2>(bank);
    if (use_vector(tile.rows)) {
      // GEMV consumes a flat vector. Only the tail needs padding in L1.
      if (size % 16 == 0) {
        DataCopy(l1_[base], x_[x_offset], DataCopyParams(1, size / 16, 0, 0));
      } else {
        DataCopy(
            l1_[base], x_[x_offset], Nd2NzParams(1, 1, size, 0, size, 1, 1, 0));
      }
    } else {
      load_matrix(l1_[base], x_[x_offset], tile.rows, size, pitch);
    }
    SetFlag<HardEvent::MTE2_MTE1>(bank);
    WaitFlag<HardEvent::MTE1_MTE2>(bank + 2);
    if (!reuse_weight) {
      load_matrix(l1_[base + d_.tile_m * d_.tile_k],
                  weight_[w_offset],
                  size,
                  tile.cols,
                  d_.n);
    }
    SetFlag<HardEvent::MTE2_MTE1>(bank + 2);
  }

  __aicore__ inline void multiply(const Tile& tile,
                                  uint32_t size,
                                  uint32_t bank,
                                  bool first) {
    const uint32_t m = round_up(tile.rows);
    const uint32_t n = round_up(tile.cols);
    const uint32_t chunk = kL0Bank / (m > n ? m : n) / 16 * 16;
    const uint32_t a = bank * kL1Bank;
    const uint32_t b = a + d_.tile_m * d_.tile_k;
    uint32_t slot = 0;
    for (uint32_t k = 0; k < size; k += chunk) {
      const uint32_t len = minimum(chunk, size - k);
      const uint32_t padded = round_up(len);
      const uint32_t dst = slot * kL0Bank;
      if (k == 0) {
        WaitFlag<HardEvent::MTE2_MTE1>(bank);
      }
      WaitFlag<HardEvent::M_MTE1>(slot);
      if (use_vector(tile.rows)) {
        LoadData(l0a_[dst],
                 l1_[a + k],
                 LoadData2DParams(0, (padded + 255) / 256, 1, 0, 0, false, 0));
      } else {
        for (uint32_t row = 0; row < m; row += 16) {
          LoadData(l0a_[dst + row * padded],
                   l1_[a + k * m + row * 16],
                   LoadData2DParams(0, padded / 16, m / 16, 0, 0, false, 0));
        }
      }
      if (k + len == size) {
        SetFlag<HardEvent::MTE1_MTE2>(bank);
      }
      if (k == 0) {
        WaitFlag<HardEvent::MTE2_MTE1>(bank + 2);
      }
      for (uint32_t row = 0; row < padded; row += 16) {
        LoadData(
            l0b_[dst + row * n],
            l1_[b + (k + row) * 16],
            LoadData2DParams(0, n / 16, round_up(size) / 16, 0, 0, true, 0));
      }
      if (k + len == size) {
        SetFlag<HardEvent::MTE1_MTE2>(bank + 2);
      }

      SetFlag<HardEvent::MTE1_M>(slot);
      WaitFlag<HardEvent::MTE1_M>(slot);
      const bool init = first && k == 0;
      if (init) {
        WaitFlag<HardEvent::FIX_M>(0);
      }
      const uint32_t rows = use_vector(tile.rows) ? 1 : m;
      Mmad(acc_,
           l0a_[dst],
           l0b_[dst],
           MmadParams(rows, tile.cols, len, 0, false, init));
      PipeBarrier<PIPE_M>();
      SetFlag<HardEvent::M_MTE1>(slot);
      slot ^= 1;
    }
  }

  __aicore__ inline void store(const Tile& tile) {
    const uint32_t pitch = d_.heads * d_.n;
    const uint64_t offset =
        uint64_t{tile.m} * pitch + tile.head * d_.n + tile.n;
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsV220 params(
        tile.cols, tile.rows, round_up(tile.rows), pitch, false);
    params.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(output_[offset], acc_, params);
    SetFlag<HardEvent::FIX_M>(0);
  }

  const PpMatmulEinsumTiling& d_;
  Global x_;
  Global weight_;
  Global output_;
  Local l1_{TPosition::A1, 0, 2 * kL1Bank};
  Local l0a_{TPosition::A2, 0, 2 * kL0Bank};
  Local l0b_{TPosition::B2, 0, 2 * kL0Bank};
  LocalTensor<float> acc_{TPosition::CO1, 0, 128 * 256};
};
}  // namespace

extern "C" __global__ __aicore__ void xllm_kernel_pp_matmul_einsum(
    GM_ADDR x,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  REGISTER_TILING_DEFAULT(PpMatmulEinsumTiling);
  GET_TILING_DATA_WITH_STRUCT(PpMatmulEinsumTiling, data, tiling);
  AscendC::SetLoadDataPaddingValue<uint64_t>(0);
  AscendC::SetAtomicNone();
  if (TILING_KEY_IS(0)) {
    Projection<false, false>(x, weight, output, data).run();
  } else if (TILING_KEY_IS(1)) {
    Projection<true, false>(x, weight, output, data).run();
  } else if (TILING_KEY_IS(2)) {
    Projection<false, true>(x, weight, output, data).run();
  } else if (TILING_KEY_IS(3)) {
    Projection<true, true>(x, weight, output, data).run();
  }
}
