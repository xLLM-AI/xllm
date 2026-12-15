/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/batch/dit_batch.h"

#include <glog/logging.h>

#include <cstdint>
#include <utility>

#include "core/framework/batch/dit_forward_input_builder.h"

namespace xllm {

void DiTBatch::add(std::shared_ptr<DiTRequest> request) {
  CHECK(request != nullptr);
  request_vec_.emplace_back(std::move(request));
}

DiTForwardInput DiTBatch::prepare_forward_input() {
  return DiTForwardInputBuilder(request_vec_).build_forward_input();
}

void DiTBatch::process_forward_output(const DiTForwardOutput& output) {
  // The Python driver returns no media when a video job stops between steps.
  if (output.tensors.empty() && request_vec_.size() == 1) {
    auto& request = request_vec_.front();
    const auto& state = request->state();
    auto prompt =
        state.input_params().tensor_sources.get_named_tensor("prompt_embed");
    if (state.request_kind() == DiTRequestKind::kVideo && prompt &&
        prompt->get().parameters.count("video_job_id")) {
      request->set_cancel();
      return;
    }
  }
  CHECK(request_vec_.size() == output.tensors.size());
  CHECK(output.audio_tensors.empty() ||
        output.audio_tensors.size() == output.tensors.size());
  for (int32_t idx = 0; idx < static_cast<int32_t>(request_vec_.size());
       ++idx) {
    auto& request = request_vec_[idx];
    const torch::Tensor audio_output = output.audio_tensors.empty()
                                           ? torch::Tensor()
                                           : output.audio_tensors[idx];
    request->handle_forward_output(output.tensors[idx], audio_output);
  }
}

}  // namespace xllm
