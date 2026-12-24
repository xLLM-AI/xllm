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

#include "core/runtime/acl_graph_bucket_policy.h"

#include <algorithm>

#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"

namespace xllm::npu {

std::optional<std::string> kv_capacity_mode(const ModelArgs& args,
                                            std::string_view algorithm,
                                            int32_t num_speculative_tokens) {
  if (num_speculative_tokens == 0) {
    return "fixed_device";
  }
  if (!SpeculativeConfig::is_mtp_algorithm(algorithm) ||
      args.n_routed_experts() != 0) {
    return std::nullopt;
  }
  const auto& type = args.model_type();
  if (type == "qwen3_5_mtp") {
    return "fixed_device";
  }
  if (type == "qwen3_5" || type == "qwen3_5_text") {
    return args.supports_multimodal() ? "host" : "device";
  }
  return std::nullopt;
}

bool is_acl_graph_decode_capture_allowed(uint32_t batch_size,
                                         uint32_t max_batch_size,
                                         uint32_t dp_size,
                                         bool is_graph_warmup,
                                         uint32_t num_tokens) {
  if (batch_size == 0 || dp_size == 0) {
    return false;
  }
  const uint32_t max_full_local_batch_size = max_batch_size / dp_size;
  const uint32_t max_local_batch_size =
      max_full_local_batch_size + (max_batch_size % dp_size != 0);
  if (batch_size > max_local_batch_size) {
    return false;
  }
  if (is_graph_warmup) {
    return true;
  }
  const uint64_t first_global_batch_size = std::max<uint64_t>(
      dp_size, static_cast<uint64_t>(batch_size - 1) * dp_size + 1);
  const uint64_t last_global_batch_size = std::min<uint64_t>(
      max_batch_size, static_cast<uint64_t>(batch_size) * dp_size);
  for (uint64_t global_batch_size = first_global_batch_size;
       global_batch_size <= last_global_batch_size;
       ++global_batch_size) {
    if (is_acl_graph_compatibility_batch_size(global_batch_size,
                                              max_batch_size)) {
      return true;
    }
  }

  if (num_tokens <= batch_size || batch_size > max_full_local_batch_size) {
    return false;
  }
  const uint32_t query_width = num_tokens / batch_size;
  const uint64_t max_token_batch_size =
      static_cast<uint64_t>(max_full_local_batch_size) * query_width;
  return is_acl_graph_compatibility_batch_size(num_tokens,
                                               max_token_batch_size);
}

}  // namespace xllm::npu
