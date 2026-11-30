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

#include "attention_runner.h"

#include <glog/logging.h>

#include "core/common/global_flags.h"
#include "core/framework/config/execution_config.h"
#include "cuda_ops_api.h"
#include "global_capture_instance.h"

namespace xllm {
namespace kernel {
namespace cuda {

void AttentionRunner::run_capture(const std::string& uri,
                                  torch::Tensor float_workspace_buffer,
                                  torch::Tensor int_workspace_buffer,
                                  torch::Tensor query,
                                  torch::Tensor key,
                                  torch::Tensor value,
                                  int64_t sliding_window,
                                  double sm_scale,
                                  torch::Tensor output) {
  // Temporarily end graph capture
  ::xllm::runtime::cuda::GlobalCaptureInstance::get_instance()
      .temporarily_end_graph();

  uri_ = uri;

  float_workspace_buffer_ = float_workspace_buffer;
  int_workspace_buffer_ = int_workspace_buffer;
  query_ = query;
  key_ = key;
  value_ = value;
  output_ = output;
  sliding_window_ = sliding_window;
  scale_ = sm_scale;

  // During piecewise graph capture, we don't execute attention here.
  // The attention will be executed in the replay phase together with the
  // captured MLP graphs to ensure correct execution order.

  // Resume graph capture
  ::xllm::runtime::cuda::GlobalCaptureInstance::get_instance()
      .temporarily_begin_graph();
}

void AttentionRunner::run_replay(const AttentionReplayParams& params) {
  // Slice query and output based on actual_num_tokens
  torch::Tensor query_slice =
      query_.slice(/*dim=*/0, /*start=*/0, /*end=*/params.actual_num_tokens);
  torch::Tensor key_slice =
      key_.slice(/*dim=*/0, /*start=*/0, /*end=*/params.actual_num_tokens);
  torch::Tensor value_slice =
      value_.slice(/*dim=*/0, /*start=*/0, /*end=*/params.actual_num_tokens);
  torch::Tensor output_slice =
      output_.slice(/*dim=*/0, /*start=*/0, /*end=*/params.actual_num_tokens);

  // TODO: support output_lse for replay
  std::optional<torch::Tensor> output_lse = std::nullopt;
  batch_prefill(uri_,  // Use captured uri
                params.plan_info,
                float_workspace_buffer_,
                int_workspace_buffer_,
                query_slice,
                key_slice,
                value_slice,
                params.q_cu_seq_lens,
                params.kv_cu_seq_lens,
                sliding_window_,
                scale_,
                output_slice,
                output_lse);
}

void batch_prefill_with_optional_piecewise_capture(
    const std::string& uri,
    ffi::Array<int64_t> plan_info,
    torch::Tensor float_workspace_buffer,
    torch::Tensor int_workspace_buffer,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor q_cu_seq_lens,
    torch::Tensor kv_cu_seq_lens,
    int64_t sliding_window,
    double sm_scale,
    torch::Tensor output,
    std::optional<torch::Tensor>& output_lse) {
  if (::xllm::ExecutionConfig::get_instance().enable_graph() &&
      ::xllm::ExecutionConfig::get_instance()
          .enable_prefill_piecewise_graph() &&
      ::xllm::runtime::cuda::GlobalCaptureInstance::get_instance()
          .is_capturing()) {
    // Create temporary runner
    AttentionRunner runner;

    runner.run_capture(uri,
                       float_workspace_buffer,
                       int_workspace_buffer,
                       query,
                       key,
                       value,
                       sliding_window,
                       sm_scale,
                       output);

    // Register to GlobalCaptureInstance
    ::xllm::runtime::cuda::GlobalCaptureInstance::get_instance()
        .register_attention_runner(std::move(runner));
    return;
  }
  // Non-piecewise mode: directly call batch_prefill
  batch_prefill(uri,
                plan_info,
                float_workspace_buffer,
                int_workspace_buffer,
                query,
                key,
                value,
                q_cu_seq_lens,
                kv_cu_seq_lens,
                sliding_window,
                sm_scale,
                output,
                output_lse);
}

}  // namespace cuda
}  // namespace kernel
}  // namespace xllm
