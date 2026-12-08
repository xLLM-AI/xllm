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

#include "layers/npu_torch/fused_infer_attention_graph.h"

#include <glog/logging.h>

#include <memory>
#include <utility>

#include "core/framework/parallel_state/process_group.h"
#include "kernels/npu/npu_ops_api.h"
#include "platform/npu/acl_graph_task_update_context.h"

torch::Tensor xllm::layer::detail::run_fused_infer_attention_graph(
    const std::shared_ptr<xllm::npu::AclGraphTaskUpdateContext>& graph_context,
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    const std::vector<int64_t>& actual_seq_lengths,
    const std::vector<int64_t>& actual_seq_lengths_kv,
    double scale,
    const ProcessGroup* dcp_group,
    torch::Tensor& output,
    torch::Tensor mask,
    int64_t sliding_window) {
  CHECK(graph_context != nullptr && graph_context->capturing)
      << "FIA graph update can only be registered during capture";
  const int32_t dcp_size = dcp_group ? dcp_group->world_size() : 1;
  const bool softmax_lse_flag = dcp_size > 1;
  xllm::npu::FusedInferAttentionWorkspaceSignature workspace_signature{
      .query_dtype = query.scalar_type(),
      .key_dtype = key.scalar_type(),
      .value_dtype = value.scalar_type(),
      .block_table_dtype = block_table.scalar_type(),
      .device_index = query.device().index(),
      .query_shape = query.sizes().vec(),
      .key_shape = key.sizes().vec(),
      .value_shape = value.sizes().vec(),
      .block_table_shape = block_table.sizes().vec(),
      .actual_seq_lengths = actual_seq_lengths,
      .actual_seq_lengths_kv =
          softmax_lse_flag ? std::vector<int64_t>(actual_seq_lengths_kv.size(),
                                                  block_table.size(/*dim=*/1) *
                                                      key.size(/*dim=*/1))
                           : actual_seq_lengths_kv,
      .scale = scale,
      .sliding_window_ = sliding_window,
      .masked_ = mask.defined(),
      .softmax_lse_flag = softmax_lse_flag,
  };
  torch::Tensor workspace = graph_context->fused_infer_attention_workspace;
  if (workspace.defined()) {
    CHECK(graph_context->fused_infer_attention_workspace_signature ==
          workspace_signature)
        << "FIA graph layers in one bucket require different workspaces";
  } else {
    workspace =
        xllm::kernel::npu::npu_fused_infer_attention_decode_get_max_workspace(
            query,
            key,
            value,
            block_table,
            actual_seq_lengths,
            workspace_signature.actual_seq_lengths_kv,
            scale,
            softmax_lse_flag,
            mask,
            sliding_window);
    CHECK(workspace.defined()) << "FIA graph workspace must be defined";
    graph_context->fused_infer_attention_workspace_signature =
        std::move(workspace_signature);
    graph_context->fused_infer_attention_workspace = workspace;
  }
  torch::Tensor softmax_lse =
      softmax_lse_flag
          ? torch::empty({query.size(/*dim=*/0), query.size(/*dim=*/1), 1},
                         query.options().dtype(torch::kFloat32))
          : torch::empty({0}, query.options().dtype(torch::kFloat32));
  c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
  auto event = std::make_shared<c10_npu::NPUEvent>(ACL_EVENT_EXTERNAL);
  event->block(stream);
  event->reset(stream);

  c10_npu::graph_task_group_begin(stream);
  xllm::kernel::npu::npu_fused_infer_attention_decode_out(query,
                                                          key,
                                                          value,
                                                          block_table,
                                                          actual_seq_lengths,
                                                          actual_seq_lengths_kv,
                                                          scale,
                                                          workspace,
                                                          output,
                                                          softmax_lse,
                                                          mask,
                                                          sliding_window);
  c10_npu::NPUTaskGroupHandle handle = c10_npu::graph_task_group_end(stream);

  xllm::npu::FusedInferAttentionGraphTask task;
  task.output = output;
  task.softmax_lse = softmax_lse;
  task.query = query;
  task.key = key;
  task.value = value;
  task.block_table = block_table;
  task.mask_ = std::move(mask);
  task.dcp_size = dcp_size;
  task.dcp_rank = dcp_group ? dcp_group->rank() : 0;
  task.capture_order = graph_context->next_capture_order++;
  task.handle = handle;
  task.event = std::move(event);
  graph_context->fused_infer_attention_tasks.emplace_back(std::move(task));
  return softmax_lse;
}
