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

#include "models/dit/acceleration/process_group_decision_sync.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include "core/framework/parallel_state/process_group.h"

namespace xllm {

ProcessGroupDecisionSync::ProcessGroupDecisionSync(ProcessGroup* sp_group,
                                                   ProcessGroup* cfg_group,
                                                   ProcessGroup* tp_group)
    : sp_group_(sp_group), cfg_group_(cfg_group), tp_group_(tp_group) {}

bool ProcessGroupDecisionSync::any_refresh(bool local_refresh) {
  bool any = local_refresh;
  ProcessGroup* groups[] = {sp_group_, cfg_group_, tp_group_};
  for (ProcessGroup* group : groups) {
    if (group == nullptr || group->world_size() <= 1) {
      continue;
    }
    torch::Tensor flag = torch::full(
        {1},
        local_refresh ? 1 : 0,
        torch::TensorOptions().dtype(torch::kInt64).device(group->device()));
    group->allreduce(flag);
    CHECK_EQ(flag.numel(), 1);
    const int64_t value = flag.item<int64_t>();
    if (value > 0) {
      any = true;
    }
  }
  return any;
}

}  // namespace xllm
