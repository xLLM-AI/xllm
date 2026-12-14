#include "common/error/tiling_error_log.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeMegaGdnDecode(
    gert::InferShapeContext* context) {
  const gert::Shape* qkvShape = context->GetInputShape(0);
  const gert::Shape* zShape = context->GetInputShape(1);
  const gert::Shape* convStateShape = context->GetInputShape(5);
  const gert::Shape* ssmStateShape = context->GetInputShape(8);
  OP_CHECK_NULL_WITH_CONTEXT(context, qkvShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, zShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, convStateShape);
  OP_CHECK_NULL_WITH_CONTEXT(context, ssmStateShape);

  *context->GetOutputShape(0) = *qkvShape;
  *context->GetOutputShape(1) = *convStateShape;
  *context->GetOutputShape(2) = *ssmStateShape;
  *context->GetOutputShape(3) = *zShape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaGdnDecode(
    gert::InferDataTypeContext* context) {
  const ge::DataType qkvDtype = context->GetInputDataType(0);
  const ge::DataType convStateDtype = context->GetInputDataType(5);
  const ge::DataType ssmStateDtype = context->GetInputDataType(8);
  const ge::DataType zDtype = context->GetInputDataType(1);
  context->SetOutputDataType(0, qkvDtype);
  context->SetOutputDataType(1, convStateDtype);
  context->SetOutputDataType(2, ssmStateDtype);
  context->SetOutputDataType(3, zDtype);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmKernelMegaGdnDecode)
    .InferShape(InferShapeMegaGdnDecode)
    .InferDataType(InferDataTypeMegaGdnDecode);

}  // namespace ops
