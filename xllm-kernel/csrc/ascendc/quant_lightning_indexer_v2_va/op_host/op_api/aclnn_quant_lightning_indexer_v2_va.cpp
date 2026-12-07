/**
 * Copyright 2026 The xLLM Authors. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include "aclnn_quant_lightning_indexer_v2_va.h"

#include "aclnn_xllm_kernel_quant_lightning_indexer_v3_va.h"

extern "C" {
aclnnStatus aclnnXllmKernelQuantLightningIndexerV2VaGetWorkspaceSize(
    const aclTensor* query,
    const aclTensor* key,
    const aclTensor* weights,
    const aclTensor* queryScale,
    const aclTensor* keyScale,
    const aclTensor* cuSeqlensQ,
    const aclTensor* cuSeqlensK,
    const aclTensor* sequsedQ,
    const aclTensor* sequsedK,
    const aclTensor* cmpResidualK,
    const aclTensor* blockTable,
    const aclTensor* outputIdxOffset,
    const aclTensor* metadata,
    const aclTensor* candidateTopkIndex,
    int64_t topk,
    int64_t quantMode,
    int64_t maxSeqlenQ,
    char* layoutQ,
    char* layoutK,
    int64_t maskMode,
    int64_t cmpRatio,
    int64_t returnValue,
    int64_t candidateMode,
    int64_t candidateTopkBlocks,
    int64_t candidateBlockSize,
    int64_t keyStride0,
    int64_t keyDequantScaleStride0,
    const aclTensor* sparseIndices,
    const aclTensor* sparseValues,
    const aclTensor* candidateTopkIndexOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor) {
  return aclnnXllmKernelQuantLightningIndexerV3VaGetWorkspaceSize(
      query,
      key,
      weights,
      queryScale,
      keyScale,
      cuSeqlensQ,
      cuSeqlensK,
      sequsedQ,
      sequsedK,
      cmpResidualK,
      blockTable,
      outputIdxOffset,
      metadata,
      candidateTopkIndex,
      nullptr,
      nullptr,
      topk,
      quantMode,
      maxSeqlenQ,
      layoutQ,
      layoutK,
      maskMode,
      cmpRatio,
      returnValue,
      candidateMode,
      candidateTopkBlocks,
      candidateBlockSize,
      keyStride0,
      keyDequantScaleStride0,
      false,
      1,
      0,
      1,
      sparseIndices,
      sparseValues,
      candidateTopkIndexOut,
      nullptr,
      workspaceSize,
      executor);
}

aclnnStatus aclnnXllmKernelQuantLightningIndexerV2Va(void* workspace,
                                                     uint64_t workspaceSize,
                                                     aclOpExecutor* executor,
                                                     aclrtStream stream) {
  return aclnnXllmKernelQuantLightningIndexerV3Va(
      workspace, workspaceSize, executor, stream);
}

}  // extern "C"
