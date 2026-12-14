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

#pragma once

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {

class JsonReader;

// Resolved decode geometry shared by scheduler profiling and graph warmup.
struct DecodeGraphWarmupConfig {
  int32_t num_speculative_tokens = 0;
  bool enable_graph_mode_decode_no_padding = false;
  int32_t max_graph_batch_size = 0;
  std::string speculative_algorithm;
};

class ExecutionConfig final {
 public:
  ExecutionConfig() = default;
  ~ExecutionConfig() = default;

  static ExecutionConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();

  static void validate_python_graph_dp(int32_t dp_size,
                                       bool enable_torch_compile);
  static void validate_python_graph_model(std::string_view model_type,
                                          int32_t layerwise_split_size,
                                          bool enable_graph,
                                          bool enable_torch_compile);

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "EXECUTION OPTIONS",
        {"extension_impl",
         "enable_graph",
         "enable_static_kernel",
         "static_kernel_cache_dir",
         "disable_graph_warmup",
         "enable_graph_mm_encoder",
         "mm_encoder_graph_capture_shapes",
         "enable_graph_double_buffer",
         "enable_graph_mode_decode_no_padding",
         "enable_prefill_piecewise_graph",
         "enable_graph_vmm_pool",
         "max_tokens_for_graph_mode",
         "acl_graph_decode_batch_size_limit",
         "enable_shm",
         "use_contiguous_input_buffer",
         "input_shm_size",
         "output_shm_size",
         "random_seed",
         "enable_fia_decode",
         "enable_dsa_multi_stream",
         "enable_attn_dp_weight_sharding"}};
    return kOptionCategory;
  }

  // Select a native extension implementation family for registered components.
  PROPERTY(std::string, extension_impl) = "";

  PROPERTY(bool, enable_graph) = false;

  PROPERTY(bool, enable_static_kernel) = false;
  PROPERTY(std::string, static_kernel_cache_dir) = "";

  PROPERTY(bool, disable_graph_warmup) = false;

  // Whether the Python Qwen3-VL multimodal encoder is captured as graphs.
  PROPERTY(bool, enable_graph_mm_encoder) = false;

  // Encode shapes that encoder may capture; 0 also disables capture.
  PROPERTY(int32_t, mm_encoder_graph_capture_shapes) = 8;

  PROPERTY(bool, enable_graph_double_buffer) = true;

  PROPERTY(bool, enable_graph_mode_decode_no_padding) = false;

  PROPERTY(bool, enable_prefill_piecewise_graph) = false;

  PROPERTY(bool, enable_graph_vmm_pool) = true;

  PROPERTY(int32_t, max_tokens_for_graph_mode) = 2048;

  PROPERTY(int32_t, acl_graph_decode_batch_size_limit) = 16;

  PROPERTY(bool, enable_shm) = false;

  PROPERTY(bool, use_contiguous_input_buffer) = true;

  PROPERTY(uint64_t, input_shm_size) = 1024;

  PROPERTY(uint64_t, output_shm_size) = 128;

  PROPERTY(int32_t, random_seed) = -1;

  PROPERTY(bool, enable_torch_compile) = false;

  PROPERTY(bool, enable_fia_decode) = false;

  PROPERTY(bool, enable_dsa_multi_stream) = false;

  PROPERTY(bool, enable_attn_dp_weight_sharding) = false;
};

}  // namespace xllm
