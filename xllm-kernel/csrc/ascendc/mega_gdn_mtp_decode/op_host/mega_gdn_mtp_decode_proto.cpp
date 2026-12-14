/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "common/error/tiling_error_log.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeMegaGdnMtpDecode(
    gert::InferShapeContext* context) {
  const gert::Shape* qkv_shape = context->GetInputShape(0);
  const gert::Shape* z_shape = context->GetInputShape(1);
  const gert::Shape* conv_state_shape = context->GetInputShape(5);
  const gert::Shape* ssm_state_shape = context->GetInputShape(8);
  OP_CHECK_NULL_WITH_CONTEXT(context, qkv_shape);
  OP_CHECK_NULL_WITH_CONTEXT(context, z_shape);
  OP_CHECK_NULL_WITH_CONTEXT(context, conv_state_shape);
  OP_CHECK_NULL_WITH_CONTEXT(context, ssm_state_shape);

  *context->GetOutputShape(0) = *qkv_shape;
  *context->GetOutputShape(1) = *conv_state_shape;
  *context->GetOutputShape(2) = *ssm_state_shape;
  *context->GetOutputShape(3) = *z_shape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaGdnMtpDecode(
    gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  context->SetOutputDataType(1, context->GetInputDataType(5));
  context->SetOutputDataType(2, context->GetInputDataType(8));
  context->SetOutputDataType(3, context->GetInputDataType(1));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmKernelMegaGdnMtpDecode)
    .InferShape(InferShapeMegaGdnMtpDecode)
    .InferDataType(InferDataTypeMegaGdnMtpDecode);

}  // namespace ops
