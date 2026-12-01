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

namespace xllm {

class LlmForwardInput;

namespace mtp_async {

// Refresh the verifier-conditioned draft prefix and select its last accepted
// row for proposal 0 in the same forward. The caller prepares B*S independent
// decode rows, with each request's block table repeated S times. Positions and
// KV lengths name the first verifier row, not the next target decode anchor.
// Negative token suffixes are padding; their writes stay beyond the live
// prefix and cannot contribute to the selected row's causal attention.
void prepare_draft_prefix_from_target(LlmForwardInput& draft_input,
                                      const torch::Tensor& accepted_tokens,
                                      const torch::Tensor& target_hidden,
                                      const torch::Tensor& base_positions,
                                      const torch::Tensor& base_kv_seq_lens,
                                      int32_t block_size);

// Applies accepted target state to the fixed [repair, current] draft layout.
// The NPU path uses one fused preparation kernel when possible and otherwise
// falls back to equivalent Torch tensor operations. Shared storage uses the
// source's final page table to refresh physical token slots in the same update;
// the template's speculative positions never remain authoritative for writes.
template <typename Source>
void prepare_next_draft_from_accepted_state(
    LlmForwardInput& draft_input,
    const Source& block_table_source,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& accepted_embeddings,
    const torch::Tensor& embedding_placeholder,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens,
    bool rebuild_expanded_decode_metadata,
    int32_t block_size,
    int32_t draft_position_offset);

}  // namespace mtp_async
}  // namespace xllm
