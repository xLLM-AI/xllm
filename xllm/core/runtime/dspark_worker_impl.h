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

#include <utility>

#include "runtime/dflash_worker_impl.h"

namespace xllm {

class DSparkWorkerImpl final : public DFlashWorkerImpl {
 public:
  using DFlashWorkerImpl::DFlashWorkerImpl;

 protected:
  bool uses_request_row_draft_kv() const override;
  bool prepare_context_kv_write(const ForwardInput& input,
                                torch::Tensor& hidden,
                                torch::Tensor& positions,
                                torch::Tensor& slots) const override;

  torch::Tensor build_draft_logits_indices(int32_t num_requests) const override;

  std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const ForwardInput& input,
      ForwardInput& validate_input,
      ForwardInput& draft_forward_input) override;
};

}  // namespace xllm
