// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include "reshape_paged_cache/reshape_paged_cache_tiling.h"

#include <algorithm>
#include <cmath>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

ge::graphStatus infer_shape(gert::InferShapeContext* ctx) {
  *ctx->GetOutputShape(0) = *ctx->GetInputShape(3);
  *ctx->GetOutputShape(1) = *ctx->GetInputShape(4);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus tile(gert::TilingContext* ctx) {
  const auto& key = ctx->GetInputShape(0)->GetOriginShape();
  const auto& value = ctx->GetInputShape(1)->GetOriginShape();
  const auto& cache = ctx->GetInputShape(3)->GetOriginShape();
  const bool nz =
      ge::GetPrimaryFormat(ctx->GetInputDesc(3)->GetStorageFormat()) ==
      ge::FORMAT_FRACTAL_NZ;
  const int64_t page_size = cache.GetDim(nz ? 2 : 1);
  const int64_t element_size =
      ge::GetSizeByDataType(ctx->GetInputDesc(0)->GetDataType());
  const int64_t key_bytes = key.GetDim(1) * key.GetDim(2) * element_size;
  const int64_t value_bytes = value.GetDim(1) * value.GetDim(2) * element_size;
  const int64_t tokens = key.GetDim(0);
  const auto stride_bytes = [ctx, tokens, element_size](int32_t input,
                                                        int64_t width) {
    const auto* stride = ctx->GetInputStride(input);
    return tokens > 1 && stride && stride->GetDimNum() == 3
               ? stride->GetStride(0) * element_size
               : width;
  };
  const int64_t key_stride = stride_bytes(0, key_bytes);
  const int64_t value_stride = stride_bytes(1, value_bytes);
  platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAiv();
  if (!cores || tokens < 1 || tokens > UINT32_MAX || key_bytes < 1 ||
      value_bytes < 1 || key_stride < key_bytes || value_stride < value_bytes ||
      key_stride > UINT32_MAX || value_stride > UINT32_MAX || page_size < 1 ||
      page_size > UINT32_MAX / 32) {
    return ge::GRAPH_FAILED;
  }
  auto& data = *ctx->GetTilingData<ReshapePagedCacheTiling>();
  data.tokens = tokens;
  data.page_size = page_size;
  data.capacity = std::min<int64_t>(cache.GetDim(0) * page_size, UINT32_MAX);
  data.key_bytes = key_bytes;
  data.value_bytes = value_bytes;
  data.key_stride = key_stride;
  data.value_stride = value_stride;
  const int64_t pitch = (std::max(key_bytes, value_bytes) + 31) / 32 * 32;
  // Each NZ bank reserves half its space for the transposed tile.
  const int64_t tile_bytes = nz ? kCacheTileBytes / 2 : kCacheTileBytes;
  data.tile_rows = std::max<int64_t>(1, tile_bytes / pitch);
  if (nz) {
    data.tile_rows = std::min<uint32_t>(data.tile_rows, UINT8_MAX);
  }

  // Balance per-core startup against bytes per core. NZ scatters one
  // 32-byte group at a time, so it benefits from more parallel writers.
  const double bytes = static_cast<double>(tokens) * (key_bytes + value_bytes);
  const double bytes_per_unit = nz ? 1024.0 : 4096.0;
  const uint32_t writers =
      static_cast<uint32_t>(std::ceil(std::sqrt(bytes / bytes_per_unit)));
  const uint32_t blocks = std::min({cores, data.tokens, writers});
  const bool single = blocks == data.tokens && pitch <= kCacheTileBytes;
  ctx->SetTilingKey((nz ? 2 : 0) + (single ? 0 : 1));
  ctx->SetBlockDim(blocks);
  ctx->GetWorkspaceSizes(1)[0] = 0;
  return ctx->SetScheduleMode(0);
}

}  // namespace

IMPL_OP_INFERSHAPE(XllmKernelReshapePagedCache).InferShape(infer_shape);
IMPL_OP_OPTILING(XllmKernelReshapePagedCache).Tiling(tile);
}  // namespace optiling
