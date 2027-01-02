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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/framework/model/model_args.h"

namespace xllm {

// Logical matrix FLOPs for one DP shard, counting a multiply-add as two
// operations. Use global model dimensions, independent of TP/CP partitioning.
inline std::optional<double> estimate_serving_flops(
    const ModelArgs& args,
    const std::vector<int32_t>& kv_seq_lens,
    const std::vector<int32_t>& kv_cache_tokens_nums,
    int64_t logits_rows) {
  // Only dense, gated decoders with full causal attention use this cost model.
  const auto& type = args.model_type();
  if ((type != "qwen2" && type != "qwen3" && type != "llama" &&
       type != "llama3") ||
      args.embedding_mode() || args.encoder_embedding_mode() ||
      args.sliding_window() > 0 || args.n_routed_experts() > 0) {
    return std::nullopt;
  }
  const int64_t kv_heads = args.n_kv_heads().value_or(args.n_heads());
  if (args.hidden_size() <= 0 || args.intermediate_size() <= 0 ||
      args.n_layers() <= 0 || args.n_heads() <= 0 || kv_heads <= 0 ||
      args.head_dim() <= 0 || args.vocab_size() <= 0 || kv_seq_lens.empty() ||
      kv_seq_lens.size() != kv_cache_tokens_nums.size()) {
    return std::nullopt;
  }

  double tokens = 0;
  double attention_pairs = 0;
  for (size_t i = 0; i < kv_seq_lens.size(); ++i) {
    const double cached = kv_cache_tokens_nums[i];
    const double queries = kv_seq_lens[i] - cached;
    if (cached < 0 || queries <= 0) {
      return std::nullopt;
    }
    // Each new query sees the cached prefix and a causal triangle of new keys.
    tokens += queries;
    attention_pairs += queries * (cached + (queries + 1) / 2);
  }

  const double hidden = args.hidden_size();
  const double head_dim = args.head_dim();
  const double query_width = args.n_heads() * head_dim;
  const double kv_width = kv_heads * head_dim;
  // Q/K/V and output projections, then gate/up/down projections.
  const double projections = 4 * hidden * (query_width + kv_width) +
                             6 * hidden * args.intermediate_size();
  const double attention = 4 * query_width * attention_pairs;
  const double lm_head = 2 * hidden * args.vocab_size() * logits_rows;
  return args.n_layers() * (tokens * projections + attention) + lm_head;
}

}  // namespace xllm
