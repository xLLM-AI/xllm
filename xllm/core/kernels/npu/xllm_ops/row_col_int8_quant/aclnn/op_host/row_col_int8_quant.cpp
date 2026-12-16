/* Copyright 2026 The xLLM Authors.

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

#include <algorithm>
#include <cstdint>

#include "core/kernels/npu/xllm_ops/row_col_int8_quant/aclnn/op_kernel/row_col_int8_quant_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

ge::graphStatus tile(gert::TilingContext* context) {
  const auto& shape = context->GetInputShape(0)->GetStorageShape();
  if (context->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT16 ||
      shape.GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  const int64_t rows = shape.GetDim(0);
  const int64_t cols = shape.GetDim(1);
  if (rows < 1 || rows > 4096 || cols < 2 || cols > 4096 || cols % 2 != 0) {
    return ge::GRAPH_FAILED;
  }
  auto* tiling = context->GetTilingData<RowColInt8QuantTilingData>();
  tiling->rows = static_cast<uint32_t>(rows);
  tiling->cols = static_cast<uint32_t>(cols);
  const uint32_t tiles =
      ((tiling->rows + 63) / 64) * ((tiling->cols + 255) / 256);
  context->SetBlockDim(std::min(48u, tiles));
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  context->GetWorkspaceSizes(1)[0] =
      tiles * (64 + 256) * sizeof(float) + platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

}  // namespace
}  // namespace optiling

namespace ge {
namespace {

ge::graphStatus infer_shape(gert::InferShapeContext* context) {
  const auto& x = *context->GetInputShape(0);
  if (x.GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  *context->GetOutputShape(0) = x;
  *context->GetOutputShape(1) = x;
  for (size_t axis = 0; axis < 2; ++axis) {
    auto* stats = context->GetOutputShape(axis + 2);
    stats->SetDimNum(1);
    stats->SetDim(0, x.GetDim(axis));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus infer_data_type(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, ge::DT_INT8);
  context->SetOutputDataType(1, ge::DT_INT8);
  context->SetOutputDataType(2, ge::DT_FLOAT);
  context->SetOutputDataType(3, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}

}  // namespace
}  // namespace ge

namespace ops {
class RowColInt8Quant final : public OpDef {
 public:
  explicit RowColInt8Quant(const char* name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("qRow")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("qCol")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("rowAbsmax")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("colAbsmax")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->SetInferShape(ge::infer_shape).SetInferDataType(ge::infer_data_type);

    this->AICore().SetTiling(optiling::tile);
    this->AICore().AddConfig("ascend910_93");
  }
};

OP_ADD(RowColInt8Quant);
}  // namespace ops
