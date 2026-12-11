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

#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#endif

#include "torch_npu/csrc/core/npu/NPUEvent.h"
#include "torch_npu/csrc/core/npu/NPUGraph.h"

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace xllm::kernel::npu {
class FusedInferAttentionDecodeWorkspace;
}

namespace xllm {
class ModelParams;
}

namespace xllm::npu {

constexpr int64_t kCausalConv1dGraphPadSlotId = -1;
constexpr int64_t kCausalConv1dActivationSilu = 1;
constexpr int64_t kCausalConv1dRunModeForward = 0;
constexpr int64_t kCausalConv1dRunModeUpdate = 1;

struct CausalConv1dGraphTask {
  torch::Tensor output;
  torch::Tensor x;
  torch::Tensor weight;
  torch::Tensor conv_state;
  uint64_t capture_order = 0;
  c10_npu::NPUTaskGroupHandle handle{};
  std::shared_ptr<c10_npu::NPUEvent> event;
};

class FusedInferAttentionWorkspaceSignature {
 public:
  torch::ScalarType query_dtype;
  torch::ScalarType key_dtype;
  torch::ScalarType value_dtype;
  torch::ScalarType block_table_dtype;
  c10::DeviceIndex device_index;
  std::vector<int64_t> query_shape;
  std::vector<int64_t> key_shape;
  std::vector<int64_t> value_shape;
  std::vector<int64_t> block_table_shape;
  std::vector<int64_t> query_offsets_;
  std::vector<int64_t> actual_seq_lengths_kv;
  bool softmax_lse_flag = false;
  int64_t sliding_window_ = 0;
  bool is_causal_ = true;

  bool operator==(const FusedInferAttentionWorkspaceSignature&) const = default;
};

struct FusedInferAttentionGraphTask {
  torch::Tensor output;
  torch::Tensor softmax_lse;
  torch::Tensor query;
  torch::Tensor key;
  torch::Tensor value;
  torch::Tensor block_table;
  int32_t dcp_size = 1;
  int32_t dcp_rank = 0;
  uint64_t capture_order = 0;
  c10_npu::NPUTaskGroupHandle handle{};
  std::shared_ptr<c10_npu::NPUEvent> event;
};

class AclGraphTaskUpdateContext final {
 public:
  AclGraphTaskUpdateContext(const torch::Device& device,
                            const ModelParams& capture_params,
                            bool use_fia_decode);

  std::vector<c10::SymInt> prepare_fused_infer_attention_update(
      c10::ArrayRef<int32_t> kv_lengths) const;

  void update_fused_infer_attention_task(
      size_t index,
      c10::SymIntArrayRef kv_lengths,
      const c10_npu::NPUStream& update_stream);

  void end_capture() { capturing = false; }

  bool capturing = true;
  uint64_t next_capture_order = 0;
  std::vector<CausalConv1dGraphTask> causal_conv1d_tasks;
  std::vector<FusedInferAttentionGraphTask> fused_infer_attention_tasks;
  std::optional<FusedInferAttentionWorkspaceSignature>
      fused_infer_attention_workspace_signature;
  std::shared_ptr<const kernel::npu::FusedInferAttentionDecodeWorkspace>
      fused_infer_attention_workspace;
};

}  // namespace xllm::npu
