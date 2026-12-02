/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE.
 */

#ifndef OP_API_ACLNN_RECURRENT_KDA_H
#define OP_API_ACLNN_RECURRENT_KDA_H

#include "aclnn/aclnn_base.h"
#include "csrc/ascendc/gamma_add_rms_norm/op_host/op_api/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnXllmKernelRecurrentKdaGetWorkspaceSize(
    const aclTensor* query,
    const aclTensor* key,
    const aclTensor* value,
    const aclTensor* gate,
    const aclTensor* beta,
    aclTensor* initialStateRef,
    const aclTensor* cuSeqlensOptional,
    const aclTensor* ssmStateIndicesOptional,
    const aclTensor* aLogOptional,
    const aclTensor* dtBiasOptional,
    const aclTensor* numAcceptedTokensOptional,
    const char* layout,
    double scale,
    bool outputFinalState,
    bool inplaceFinalState,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool safeGate,
    double lowerBound,
    bool stateVFirst,
    const aclTensor* attnOut,
    const aclTensor* finalState,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnXllmKernelRecurrentKda(void* workspace,
                                                  uint64_t workspaceSize,
                                                  aclOpExecutor* executor,
                                                  aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_ACLNN_RECURRENT_KDA_H
