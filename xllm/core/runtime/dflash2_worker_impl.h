/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "runtime/dflash_worker_impl.h"

namespace xllm {

template <typename TargetInput>
class DFlash2WorkerImpl final : public DFlashWorkerImpl<TargetInput> {
 public:
  using DFlashWorkerImpl<TargetInput>::DFlashWorkerImpl;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 protected:
  using DFlashWorkerImpl<TargetInput>::draft_impl_;
  using DFlashWorkerImpl<TargetInput>::draft_vocab_;
  using DFlashWorkerImpl<TargetInput>::impl_;
  using DFlashWorkerImpl<TargetInput>::options_;
  using DFlashWorkerImpl<TargetInput>::prepare_stream_;
  using DFlashWorkerImpl<TargetInput>::target_is_hybrid_recurrent_;
  using DFlashWorkerImpl<TargetInput>::anchor_token_ids;
  using DFlashWorkerImpl<TargetInput>::finalize_verify;
  using DFlashWorkerImpl<TargetInput>::make_draft_query_input;
  using DFlashWorkerImpl<TargetInput>::prepare_query_inputs;
  using DFlashWorkerImpl<TargetInput>::prepare_validate_inputs;
  using DFlashWorkerImpl<TargetInput>::run_draft_forward;
  using DFlashWorkerImpl<TargetInput>::run_target_forward;

  std::optional<ForwardOutput> run_draft_and_verify(
      const TargetInput& input) override;
};

}  // namespace xllm
