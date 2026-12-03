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

#ifndef ACLNN_QUANT_LIGHTNING_INDEXER_V2_VA_H
#define ACLNN_QUANT_LIGHTNING_INDEXER_V2_VA_H

#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus
aclnnXllmKernelQuantLightningIndexerV2VaGetWorkspaceSize(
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
    aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus
aclnnXllmKernelQuantLightningIndexerV2Va(void* workspace,
                                         uint64_t workspaceSize,
                                         aclOpExecutor* executor,
                                         aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
