/* Copyright 2025-2026 The xLLM Authors.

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

#pragma once

#include <glog/logging.h>

#include <cstdint>
#include <vector>

#include "core/framework/model/model_args.h"

namespace xllm::layer {

struct DsaTopkShareDecision {
  bool reuse_topk = false;
  bool output_topk = false;
};

// Cross-step MTP reuse is a backend-independent DSA policy. Backends own the
// carrier representation used to transport their top-k state between steps.
inline bool is_mtp_dsa_topk_reuse_enabled(const ModelArgs& args) {
  return args.model_type().ends_with("_mtp") &&
         args.index_share_for_mtp_iteration() && has_dsa_indexer(args);
}

// Only full attention layers participate in the cross-layer top-k relay.
class DsaTopkSharePlan final {
 public:
  explicit DsaTopkSharePlan(const ModelArgs& args) {
    const int64_t num_layers = args.n_layers();
    decisions_.resize(static_cast<size_t>(num_layers));

    bool next_dsa_reuses = false;
    for (int64_t layer_id = num_layers; layer_id-- > 0;) {
      if (!is_full_attention_layer(args, layer_id)) {
        continue;
      }
      DsaTopkShareDecision& decision =
          decisions_[static_cast<size_t>(layer_id)];
      decision.reuse_topk = is_shared_indexer_layer(args, layer_id);
      decision.output_topk = !decision.reuse_topk && next_dsa_reuses;
      next_dsa_reuses = decision.reuse_topk;
    }
  }

  const DsaTopkShareDecision& decision_for(int32_t layer_id) const {
    CHECK_GE(layer_id, 0) << "DSA top-k sharing layer id must be non-negative.";
    CHECK_LT(static_cast<size_t>(layer_id), decisions_.size())
        << "DSA top-k sharing layer id exceeds num_hidden_layers.";
    return decisions_[static_cast<size_t>(layer_id)];
  }

 private:
  std::vector<DsaTopkShareDecision> decisions_;
};

}  // namespace xllm::layer
