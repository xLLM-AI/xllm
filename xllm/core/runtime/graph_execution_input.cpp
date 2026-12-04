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

#include "core/runtime/graph_execution_input.h"

#include <glog/logging.h>

#include "core/layers/common/attention_metadata_builder.h"

namespace xllm {

std::shared_ptr<layer::AttentionMetadata> build_graph_attention_metadata(
    const ModelParamsView& params,
    const ModelArgs& args) {
  const layer::AttentionMetadataBuildOptions build_options{.skip_cu_seq_lens =
                                                               true};
  std::shared_ptr<layer::AttentionMetadata> attn_metadata =
      std::make_shared<layer::AttentionMetadata>(
          layer::AttentionMetadataBuilder::build(params,
                                                 args.enable_mla(),
                                                 /*attn_mask=*/{},
                                                 /*device=*/std::nullopt,
                                                 build_options));
  attn_metadata->enable_cuda_graph = true;
  return attn_metadata;
}

torch::Tensor materialize_graph_speculative_verify_tokens(
    const torch::Tensor& tokens,
    const GraphInputView& graph_input) {
  const torch::Tensor& verify_tokens =
      graph_input.input_tokens_override.defined()
          ? graph_input.input_tokens_override
          : tokens;
  const auto& draft_token_sources = graph_input.spec_verify_draft_token_sources;
  if (draft_token_sources.empty()) {
    return verify_tokens;
  }
  CHECK_EQ(verify_tokens.dim(), 1);
  const int64_t verify_width =
      static_cast<int64_t>(draft_token_sources.size()) + 1;
  const auto verify_rows = verify_tokens.view({-1, verify_width});
  const int64_t batch_size = verify_rows.size(/*dim=*/0);
  for (int64_t column = 1; column < verify_width; ++column) {
    const torch::Tensor& source = draft_token_sources[column - 1];
    CHECK_EQ(source.numel(), batch_size);
    verify_rows.select(/*dim=*/1, column)
        .copy_(source.flatten(), /*non_blocking=*/true);
  }
  return verify_tokens;
}

}  // namespace xllm
