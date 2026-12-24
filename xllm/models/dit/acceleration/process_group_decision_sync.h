/* Copyright 2026 The xLLM Authors.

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

#include "models/dit/acceleration/diffusion_acceleration.h"

namespace xllm {

class ProcessGroup;

// Synchronizes the per-step refresh decision across every DiT parallel rank.
// The collective is executed on every step by every participating rank, in the
// fixed order sp -> cfg -> tp, so a single rank requesting a refresh forces a
// consistent full DiT forward before the transformer call on all ranks.
class ProcessGroupDecisionSync final : public DiTAccelerationDecisionSync {
 public:
  explicit ProcessGroupDecisionSync(ProcessGroup* sp_group,
                                    ProcessGroup* cfg_group,
                                    ProcessGroup* tp_group = nullptr);
  bool any_refresh(bool local_refresh) override;

 private:
  ProcessGroup* sp_group_ = nullptr;
  ProcessGroup* cfg_group_ = nullptr;
  ProcessGroup* tp_group_ = nullptr;
};

}  // namespace xllm
