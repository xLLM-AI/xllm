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

#include "pp_matmul_einsum/pp_matmul_einsum_tiling.h"

#include <algorithm>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

ge::graphStatus infer_shape(gert::InferShapeContext* ctx) {
  const auto& x = *ctx->GetInputShape(0);
  const auto& weight = *ctx->GetInputShape(1);
  if (x.GetDimNum() != 3 || weight.GetDimNum() != 3 ||
      x.GetDim(1) != weight.GetDim(0) || x.GetDim(2) != weight.GetDim(1)) {
    return ge::GRAPH_FAILED;
  }
  auto* output = ctx->GetOutputShape(0);
  *output = x;
  output->SetDim(2, weight.GetDim(2));
  return ge::GRAPH_SUCCESS;
}

// Keep PP's direction and tie breaking so each core retains its K order.
bool swizzle_by_n(PpMatmulEinsumTiling& data, uint32_t cores) {
  bool by_n = false;
  uint64_t best = static_cast<uint64_t>(data.k) * (uint64_t{data.m} + data.n);
  data.swizzle = 1;
  for (uint32_t i = 1; i <= cores; ++i) {
    const uint32_t j = (cores + i - 1) / i;
    by_n =
        i * data.tile_n + uint64_t{data.m} < j * data.tile_m + uint64_t{data.n};
    const uint32_t cost = by_n ? i * data.tile_n + j * data.tile_m
                               : i * data.tile_m + j * data.tile_n;
    if (cost < best || (by_n && cost == best)) {
      best = cost;
      data.swizzle = i;
    }
  }
  return by_n;
}

ge::graphStatus tile(gert::TilingContext* ctx) {
  const auto& x = ctx->GetInputShape(0)->GetOriginShape();
  const auto& weight = ctx->GetInputShape(1)->GetOriginShape();
  const int64_t m = x.GetDim(0);
  const int64_t heads = x.GetDim(1);
  const int64_t k = x.GetDim(2);
  const int64_t n = weight.GetDim(2);
  if (m < 1 || heads < 1 || k < 1 || n < 1 || m > UINT32_MAX ||
      heads > UINT32_MAX / std::max(k, n)) {
    return ge::GRAPH_FAILED;
  }

  auto& data = *ctx->GetTilingData<PpMatmulEinsumTiling>();
  data.m = m;
  data.heads = heads;
  data.k = k;
  data.n = n;
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAic();
  if (cores == 0) {
    return ge::GRAPH_FAILED;
  }

  // A 128 x 256 or 256 x 128 FP32 tile fills L0C.
  data.tile_n = std::min<int64_t>((n + 15) / 16 * 16, 256);
  data.n_tiles = (n + data.tile_n - 1) / data.tile_n;
  const uint32_t max_m = data.tile_n <= 128 ? 256 : 128;
  const int64_t columns = heads * data.n_tiles;
  int64_t row_tiles = (m + max_m - 1) / max_m;
  const int64_t waves = (columns * row_tiles + cores - 1) / cores;
  // Use idle cores in the last wave to shorten the busiest core's M tiles.
  // With split N, extra row tiles cost more repeated weight loads.
  if (data.n_tiles == 1 && waves > 1) {
    row_tiles = waves * cores / columns;
  }
  const uint32_t rows = (m + row_tiles - 1) / row_tiles;
  data.tile_m = (rows + 15) / 16 * 16;
  data.m_tiles = (m + data.tile_m - 1) / data.tile_m;

  // A and B share one 256 KiB bank in L1.
  const uint32_t max_k = 131072 / (data.tile_m + data.tile_n);
  data.tile_k = std::min<int64_t>((k + 15) / 16 * 16, max_k / 256 * 256);
  data.k_tiles = (k + data.tile_k - 1) / data.tile_k;
  const int64_t tiles = columns * data.m_tiles;
  if (tiles > UINT32_MAX) {
    return ge::GRAPH_FAILED;
  }
  data.total_tiles = tiles;
  const uint32_t blocks = std::min(data.total_tiles, cores);

  const auto* stride = ctx->GetInputStride(0);
  const bool has_stride = stride && stride->GetDimNum() == 3;
  data.token_stride = has_stride && m > 1 ? stride->GetStride(0) : heads * k;
  data.head_stride = has_stride && heads > 1 ? stride->GetStride(1) : k;
  const bool strided = data.token_stride != heads * k || data.head_stride != k;
  ctx->SetTilingKey((strided ? 2 : 0) + swizzle_by_n(data, blocks));
  ctx->SetBlockDim(blocks);
  ctx->GetWorkspaceSizes(1)[0] = 0;
  return ctx->SetScheduleMode(0);
}

}  // namespace

IMPL_OP_INFERSHAPE(XllmKernelPpMatmulEinsum).InferShape(infer_shape);
IMPL_OP_OPTILING(XllmKernelPpMatmulEinsum).Tiling(tile);
}  // namespace optiling
