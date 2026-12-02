/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of the BSD 3-Clause License (the "License"). Please
 * refer to the License for details. THIS SOFTWARE IS PROVIDED ON AN "AS IS"
 * BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "csrc/ascendc/kda_gate_cumsum/op_host/op_api/kda_gate_cumsum.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(XllmKernelKdaGateCumsum);

const std::array<const aclTensor*, 1> XllmKernelKdaGateCumsum(
    const aclTensor* g,
    const aclTensor* aLogOptional,
    const aclTensor* dtBiasOptional,
    const aclIntArray* cuSeqlensOptional,
    int64_t chunkSize,
    bool useGateInKernel,
    bool safeGate,
    double lowerBound,
    const aclTensor* gkOut,
    aclOpExecutor* executor) {
  L0_DFX(XllmKernelKdaGateCumsum,
         g,
         aLogOptional,
         dtBiasOptional,
         cuSeqlensOptional,
         chunkSize,
         useGateInKernel,
         safeGate,
         lowerBound,
         gkOut);

  const aclTensor* actualCuSeqlens = nullptr;
  if (cuSeqlensOptional != nullptr) {
    actualCuSeqlens =
        executor->ConvertToTensor(cuSeqlensOptional, DataType::DT_INT64);
    const_cast<aclTensor*>(actualCuSeqlens)
        ->SetStorageFormat(Format::FORMAT_ND);
    const_cast<aclTensor*>(actualCuSeqlens)->SetViewFormat(Format::FORMAT_ND);
    const_cast<aclTensor*>(actualCuSeqlens)
        ->SetOriginalFormat(Format::FORMAT_ND);
  }

  // The composed KDA path may keep g sequence-major, while gkOut always uses
  // the fixed head-major output contract. Use the output for logical sizes.
  const auto& gkShape = gkOut->GetViewShape();
  const int64_t rank = static_cast<int64_t>(gkShape.GetDimNum());
  const int64_t batch = rank == 4 ? gkShape.GetDim(0) : 1;
  const int64_t heads = gkShape.GetDim(rank == 4 ? 1 : 0);
  const int64_t seqlen = gkShape.GetDim(rank == 4 ? 2 : 1);
  const int64_t headDim = gkShape.GetDim(rank == 4 ? 3 : 2);
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
      XllmKernelKdaGateCumsum,
      OP_INPUT(g, aLogOptional, dtBiasOptional, actualCuSeqlens),
      OP_OUTPUT(gkOut),
      OP_ATTR(chunkSize,
              useGateInKernel,
              safeGate,
              static_cast<float>(lowerBound),
              rank,
              batch,
              seqlen,
              heads,
              headDim));
  if (ret != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "ADD_TO_LAUNCHER_LIST_AICORE XllmKernelKdaGateCumsum failed.");
    return {nullptr};
  }
  return {gkOut};
}
}  // namespace l0op
