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

#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "csrc/npu/triton_adapter/operations.h"

namespace xllm::kernel::npu {

class OperationFactory final {
 public:
  static OperationFactory& instance() {
    static OperationFactory inst;
    return inst;
  }

  L2NormFwdOp& l2norm_fwd() {
    return get_or_create<L2NormFwdOp>("l2norm_fwd_kernel2_loop");
  }

  RecurrentGatedDeltaRuleFwdOp& recurrent_gated_delta_rule_fwd() {
    return get_or_create<RecurrentGatedDeltaRuleFwdOp>(
        "fused_recurrent_gated_delta_rule_fwd_kernel");
  }

  RecurrentGatedDeltaRuleSpecFwdOp& recurrent_gated_delta_rule_spec_fwd() {
    return get_or_create<RecurrentGatedDeltaRuleSpecFwdOp>(
        "fused_recurrent_gated_delta_rule_spec_fwd_kernel");
  }

  FusedSigmoidGatingDeltaRuleUpdateOp&
  fused_sigmoid_gating_delta_rule_update() {
    return get_or_create<FusedSigmoidGatingDeltaRuleUpdateOp>(
        "fused_sigmoid_gating_delta_rule_update_kernel");
  }

  FusedQkvzbaSplitReshapeGqaR1Op& fused_qkvzba_split_reshape_gqa_r1() {
    return get_or_create<FusedQkvzbaSplitReshapeGqaR1Op>(
        "fused_qkvzba_split_reshape_cat_gqa_r1_kernel");
  }

  FusedQkvzbaSplitReshapeGqaR2Op& fused_qkvzba_split_reshape_gqa_r2() {
    return get_or_create<FusedQkvzbaSplitReshapeGqaR2Op>(
        "fused_qkvzba_split_reshape_cat_gqa_r2_kernel");
  }

  FusedQkvzbaSplitReshapeGqaR3Op& fused_qkvzba_split_reshape_gqa_r3() {
    return get_or_create<FusedQkvzbaSplitReshapeGqaR3Op>(
        "fused_qkvzba_split_reshape_cat_gqa_r3_kernel");
  }

  FusedQkvzbaSplitReshapeGqaR4Op& fused_qkvzba_split_reshape_gqa_r4() {
    return get_or_create<FusedQkvzbaSplitReshapeGqaR4Op>(
        "fused_qkvzba_split_reshape_cat_gqa_r4_kernel");
  }

 private:
  OperationFactory() = default;

  template <class T>
  T& get_or_create(const char* key) {
    static_assert(std::is_base_of_v<OperationBase, T>,
                  "T must derive from OperationBase");
    auto it = ops_.find(key);
    if (it != ops_.end()) {
      return *static_cast<T*>(it->second.get());
    }
    auto p = std::make_unique<T>();
    T* raw = p.get();
    ops_.emplace(key, std::move(p));
    return raw[0];
  }

  std::unordered_map<std::string, std::unique_ptr<OperationBase>> ops_;
};

}  // namespace xllm::kernel::npu
