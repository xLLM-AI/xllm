/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
the terms and conditions of  * CANN Open Software License Agreement Version 2.0
(the "License").  * Please refer to the License for details. You may not use
this file except in compliance with the License.  * THIS SOFTWARE IS PROVIDED ON
AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,  *
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
PARTICULAR PURPOSE.  * See LICENSE in the root of the software repository for
the full text of the License.  */

/*!
 * \file quant_lightning_indexer_v2_va_infershape.cpp
 * \brief
 */
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

#include "err/ops_err.h"
#include "log/log.h"
#include "quant_lightning_indexer_v2_va_error_log.h"

using namespace ge;

namespace ops {
constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t KEY_INDEX = 1;
constexpr uint32_t CU_SEQLENS_Q_INDEX = 5;
constexpr uint32_t ATTR_SPARSE_COUNT_INDEX = 0;
constexpr uint32_t ATTR_QUERY_LAYOUT_INDEX = 3;
constexpr uint32_t ATTR_KV_LAYOUT_INDEX = 4;
constexpr uint32_t ATTR_RETURN_VALUE_INDEX = 7;
constexpr uint32_t ATTR_CANDIDATE_MODE_INDEX = 8;
constexpr uint32_t ATTR_CANDIDATE_TOPK_BLOCKS_INDEX = 9;
constexpr uint32_t CANDIDATE_MODE_SOURCE = 1;
constexpr uint32_t CANDIDATE_TOPK_INDEX_OUTPUT_INDEX = 2;
constexpr uint32_t CANDIDATE_BLOCK_LENGTH_OUTPUT_INDEX = 3;
constexpr uint32_t CANDIDATE_TOPK_BLOCKS_FIX = 2048;
constexpr uint32_t DIM_NUM_3 = 3;
constexpr uint32_t DIM_NUM_4 = 4;

static ge::graphStatus InferShapeXllmKernelQuantLightningIndexerV3Va(
    gert::InferShapeContext* context) {
  if (context == nullptr) {
    OP_LOGE("XllmKernelQuantLightningIndexerV3Va", "context is nullptr!");
    return ge::GRAPH_FAILED;
  }
  const gert::Shape* queryShape = context->GetInputShape(QUERY_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context, queryShape);
  const gert::Shape* keyShape = context->GetInputShape(KEY_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context, keyShape);
  gert::Shape* sparseIndicesShape = context->GetOutputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, sparseIndicesShape);
  gert::Shape* sparseValuesShape = context->GetOutputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, sparseValuesShape);

  auto attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const char* inputLayoutQueryPtr =
      attrs->GetAttrPointer<char>(ATTR_QUERY_LAYOUT_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context, inputLayoutQueryPtr);
  const char* inputLayoutKeyPtr =
      attrs->GetAttrPointer<char>(ATTR_KV_LAYOUT_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context, inputLayoutKeyPtr);
  const int64_t* sparse_count = attrs->GetInt(ATTR_SPARSE_COUNT_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context, sparse_count);

  std::string inputLayoutQueryPtrStr = std::string(inputLayoutQueryPtr);
  std::string inputLayoutKeyPtrStr = std::string(inputLayoutKeyPtr);
  if (inputLayoutQueryPtrStr != "TND" && inputLayoutQueryPtrStr != "BSND") {
    OP_LOGE_FOR_INVALID_VALUE("XllmKernelQuantLightningIndexerV3Va",
                              "layout_q",
                              inputLayoutQueryPtrStr.c_str(),
                              "BSND or TND");
    return GRAPH_FAILED;
  }

  int64_t keyHeadNum = (inputLayoutKeyPtrStr == "TND") ? keyShape->GetDim(1)
                                                       : keyShape->GetDim(2);
  if (inputLayoutQueryPtrStr == "BSND") {
    sparseIndicesShape->SetDimNum(DIM_NUM_4);
    sparseIndicesShape->SetDim(0, queryShape->GetDim(0));  // 0:Dim B
    sparseIndicesShape->SetDim(1, queryShape->GetDim(1));  // 1:Dim S
    sparseIndicesShape->SetDim(2, keyHeadNum);             // 2:Dim N
    sparseIndicesShape->SetDim(3, *sparse_count);          // 3:Dim K
  } else {
    sparseIndicesShape->SetDimNum(DIM_NUM_3);
    sparseIndicesShape->SetDim(0, queryShape->GetDim(0));  // 0:Dim T
    sparseIndicesShape->SetDim(
        1, keyHeadNum);  // 1:output shape's N Dim, 2: key shape's N Dim
    sparseIndicesShape->SetDim(2, *sparse_count);  // 2:Dim K
  }
  const auto* return_value = attrs->GetInt(ATTR_RETURN_VALUE_INDEX);
  bool returnValueFlag =
      (return_value != nullptr) ? (*return_value != 0) : false;
  if (returnValueFlag) {
    *sparseValuesShape = *sparseIndicesShape;
  } else {
    sparseValuesShape->SetDimNum(1);
    sparseValuesShape->SetDim(0, 0);
  }

  // candidate_topk_index: 仅 candidate_mode=1(source) 时输出, BSND 布局 [B, S1,
  // N2, candidate_topk_blocks]
  gert::Shape* candidateTopkIndexShape =
      context->GetOutputShape(CANDIDATE_TOPK_INDEX_OUTPUT_INDEX);
  const auto* candidate_mode = attrs->GetInt(ATTR_CANDIDATE_MODE_INDEX);
  uint32_t candidateMode =
      (candidate_mode != nullptr) ? static_cast<uint32_t>(*candidate_mode) : 3U;
  if (candidateTopkIndexShape == nullptr &&
      candidateMode != CANDIDATE_MODE_SOURCE) {
    return ge::GRAPH_SUCCESS;
  }
  OP_CHECK_NULL_WITH_CONTEXT(context, candidateTopkIndexShape);
  if (candidateMode == CANDIDATE_MODE_SOURCE) {
    OP_CHECK_IF(
        inputLayoutQueryPtrStr == "TND" &&
            (inputLayoutKeyPtrStr != "PA_BBND" ||
             context->GetOptionalInputShape(CU_SEQLENS_Q_INDEX) == nullptr),
        OP_LOGE("XllmKernelQuantLightningIndexerV3Va",
                "TND candidate source requires paged keys and cu_seqlens_q."),
        return GRAPH_FAILED);
    const int64_t* candidate_topk_blocks =
        attrs->GetAttrPointer<int64_t>(ATTR_CANDIDATE_TOPK_BLOCKS_INDEX);
    int64_t candBlocks = (candidate_topk_blocks != nullptr)
                             ? *candidate_topk_blocks
                             : CANDIDATE_TOPK_BLOCKS_FIX;
    *candidateTopkIndexShape = *sparseIndicesShape;
    candidateTopkIndexShape->SetDim(sparseIndicesShape->GetDimNum() - 1,
                                    candBlocks);
  } else {
    candidateTopkIndexShape->SetDimNum(1);
    candidateTopkIndexShape->SetDim(0, 0);
  }

  // candidate_block_length_out: 仅 candidate_mode=1(source)
  // 时输出每行有效候选块数， int32 [T1, N2]（N2 = kHeadNum）；其它模式为空
  // Tensor（rank 1, dim0 = 0）。
  gert::Shape* candidateBlockLenShape =
      context->GetOutputShape(CANDIDATE_BLOCK_LENGTH_OUTPUT_INDEX);
  if (candidateBlockLenShape == nullptr) {
    return ge::GRAPH_SUCCESS;  // Legacy callers omit the valid-length output.
  }
  if (candidateMode == CANDIDATE_MODE_SOURCE) {
    // 行数口径与 tiling 的 rows 一致：TND = T1(=q.dim0)；BSND =
    // B*S1(=q.dim0*q.dim1)
    int64_t lenRows = (inputLayoutQueryPtrStr == "TND")
                          ? queryShape->GetDim(0)
                          : queryShape->GetDim(0) * queryShape->GetDim(1);
    candidateBlockLenShape->SetDimNum(2);
    candidateBlockLenShape->SetDim(0, lenRows);
    candidateBlockLenShape->SetDim(1, keyHeadNum);
  } else {
    candidateBlockLenShape->SetDimNum(1);
    candidateBlockLenShape->SetDim(0, 0);
  }

  OP_LOGD(context->GetNodeName(),
          "XllmKernelQuantLightningIndexerV3Va InferShape end.");
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeXllmKernelQuantLightningIndexerV3Va(
    gert::InferDataTypeContext* context) {
  if (context == nullptr) {
    OP_LOGE("XllmKernelQuantLightningIndexerV3Va",
            "InferDataTypeContext context is nullptr!");
    return ge::GRAPH_FAILED;
  }
  OP_LOGD(context->GetNodeName(),
          "Enter XllmKernelQuantLightningIndexerV3Va InferDataType impl.");
  // default index data type is int32
  ge::DataType outputType = ge::DT_INT32;
  context->SetOutputDataType(0, outputType);
  const auto* attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const auto* returnValue = attrs->GetInt(ATTR_RETURN_VALUE_INDEX);
  context->SetOutputDataType(
      1,
      returnValue != nullptr && *returnValue == 2 ? ge::DT_FLOAT : ge::DT_BF16);
  for (size_t i = CANDIDATE_TOPK_INDEX_OUTPUT_INDEX;
       i < context->GetComputeNodeOutputNum();
       ++i) {
    context->SetOutputDataType(i, outputType);
  }
  OP_LOGD(context->GetNodeName(),
          "XllmKernelQuantLightningIndexerV3Va InferDataType end.");
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmKernelQuantLightningIndexerV3Va)
    .InferShape(InferShapeXllmKernelQuantLightningIndexerV3Va)
    .InferDataType(InferDataTypeXllmKernelQuantLightningIndexerV3Va);
}  // namespace ops
