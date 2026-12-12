/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/jd-opensource/xllm/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#pragma once

#include "csrc/npu/triton_adapter/operation_base.h"

namespace xllm::kernel::npu {

class L2NormFwdOp final : public OperationBase {
 public:
  L2NormFwdOp() : OperationBase("l2norm_fwd_kernel2_loop") {}
};

class RecurrentGatedDeltaRuleFwdOp final : public OperationBase {
 public:
  RecurrentGatedDeltaRuleFwdOp()
      : OperationBase("fused_recurrent_gated_delta_rule_fwd_kernel") {}
};

class RecurrentGatedDeltaRuleSpecFwdOp final : public OperationBase {
 public:
  RecurrentGatedDeltaRuleSpecFwdOp()
      : OperationBase("fused_recurrent_gated_delta_rule_spec_fwd_kernel") {}
};

class FusedSigmoidGatingDeltaRuleUpdateOp final : public OperationBase {
 public:
  FusedSigmoidGatingDeltaRuleUpdateOp()
      : OperationBase("fused_sigmoid_gating_delta_rule_update_kernel") {}
};

class FusedQkvzbaSplitReshapeGqaR1Op final : public OperationBase {
 public:
  FusedQkvzbaSplitReshapeGqaR1Op()
      : OperationBase("fused_qkvzba_split_reshape_cat_gqa_r1_kernel") {}
};

class FusedQkvzbaSplitReshapeGqaR2Op final : public OperationBase {
 public:
  FusedQkvzbaSplitReshapeGqaR2Op()
      : OperationBase("fused_qkvzba_split_reshape_cat_gqa_r2_kernel") {}
};

class FusedQkvzbaSplitReshapeGqaR3Op final : public OperationBase {
 public:
  FusedQkvzbaSplitReshapeGqaR3Op()
      : OperationBase("fused_qkvzba_split_reshape_cat_gqa_r3_kernel") {}
};

class FusedQkvzbaSplitReshapeGqaR4Op final : public OperationBase {
 public:
  FusedQkvzbaSplitReshapeGqaR4Op()
      : OperationBase("fused_qkvzba_split_reshape_cat_gqa_r4_kernel") {}
};

}  // namespace xllm::kernel::npu
