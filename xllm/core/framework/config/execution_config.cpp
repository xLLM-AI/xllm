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

#include "core/framework/config/execution_config.h"

#include <glog/logging.h>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/platform/platform.h"

DEFINE_string(extension_impl,
              "",
              "Native extension implementation family for registered "
              "components, including models and executors. An empty value "
              "preserves the normal implementation selection.");

DEFINE_bool(
    enable_graph,
    false,
    "Whether to enable graph execution for decode phase. When enabled, "
    "the engine uses graph mode (CUDA Graph for GPU, ACL Graph for NPU, "
    "MLU Graph, or DCU Graph) to optimize decode performance by reducing "
    "kernel launch overhead and device idle time.");

DEFINE_bool(enable_static_kernel,
            false,
            "Compile CANN static kernels from Python ACL decode graph inputs.");

DEFINE_string(
    static_kernel_cache_dir,
    "",
    "CANN static kernel cache directory. Defaults to "
    "$XDG_CACHE_HOME/xllm/static_kernel or ~/.cache/xllm/static_kernel.");

DEFINE_bool(disable_graph_warmup,
            false,
            "Whether to skip synthetic graph warmup during engine startup. "
            "When enabled, graphs are captured lazily by real requests.");

DEFINE_bool(enable_graph_mm_encoder,
            false,
            "Whether to capture the Python Qwen3-VL multimodal encoder as ACL "
            "graphs. Requires enable_graph. The encoder is captured per encode "
            "shape and replayed for every later encode of the same shape, "
            "which removes its Host dispatch from the request.");

DEFINE_int32(mm_encoder_graph_capture_shapes,
             8,
             "How many encode shapes the Python Qwen3-VL multimodal encoder "
             "may capture as ACL graphs, when enable_graph_mm_encoder is set. "
             "A shape is the grid of every image in one encode call; it is "
             "captured on its first occurrence and replayed for every later "
             "encode of the same shape, while shapes beyond this count stay "
             "eager.");

DEFINE_bool(enable_graph_double_buffer,
            true,
            "Whether to enable double-buffered ACL graph persistent params "
            "and graph instances for NPU schedule-overlap decode.");

DEFINE_bool(enable_graph_mode_decode_no_padding,
            false,
            "Whether to enable graph execution for decode phase without "
            "padding. If true, graph will be captured with every actual num "
            "tokens, as stride is 1.");

DEFINE_bool(enable_prefill_piecewise_graph,
            false,
            "Whether to enable piecewise graph execution for prefill phase "
            "when graph mode is enabled. When enabled, attention operations "
            "use eager mode while other operations are captured in device "
            "graphs.");

constexpr bool kEnableGraphVmmPoolDefault = true;

DEFINE_bool(enable_graph_vmm_pool,
            kEnableGraphVmmPoolDefault,
            "Whether to enable VMM-backed graph memory pool for multi-shape "
            "graph memory reuse.");

DEFINE_int32(max_tokens_for_graph_mode,
             2048,
             "Maximum number of tokens for graph execution. "
             "If 0, no limit is applied.");

DEFINE_int32(acl_graph_decode_batch_size_limit,
             16,
             "Decode batch size threshold for ACL graph on NPU. "
             "When actual decode batch_size > this value, ACL graph decode "
             "falls back to eager mode to avoid OOM.");

DEFINE_bool(enable_shm,
            false,
            "Whether to enable shared memory for executing model.");

DEFINE_bool(use_contiguous_input_buffer,
            true,
            "Whether to use contiguous device input buffer for executing "
            "model.");

DEFINE_uint64(input_shm_size,
              1024,
              "Input shared memory size, default is 1GB.");

DEFINE_uint64(output_shm_size,
              128,
              "Output shared memory size, default is 128MB.");

DEFINE_int32(random_seed, -1, "Random seed for random number generator.");

DEFINE_bool(
    enable_fia_decode,
    false,
    "Enable FIA for Qwen3.5 decode attention. Applies to both target and MTP "
    "draft models. Prefill attention is unaffected.");

DEFINE_bool(enable_dsa_multi_stream,
            false,
            "Overlap projections within the Python GLM DSA indexer using "
            "SGLang NPU-style stream scheduling.");

DEFINE_bool(
    enable_attn_dp_weight_sharding,
    false,
    "Shard Python GLM MLA head-dependent attention weights across "
    "TP and DP ranks. Requires DP > 1, CP=1 and layerwise_split_size=1.");

namespace xllm {

void ExecutionConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(extension_impl);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_graph);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_static_kernel);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(static_kernel_cache_dir);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(disable_graph_warmup);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_graph_mm_encoder);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_encoder_graph_capture_shapes);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_graph_double_buffer);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_graph_mode_decode_no_padding);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_prefill_piecewise_graph);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_graph_vmm_pool);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_tokens_for_graph_mode);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(acl_graph_decode_batch_size_limit);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_shm);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(use_contiguous_input_buffer);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(input_shm_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(output_shm_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(random_seed);
  enable_torch_compile(/*value=*/false);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_fia_decode);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_dsa_multi_stream);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_attn_dp_weight_sharding);
}

void ExecutionConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(extension_impl);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_graph);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_static_kernel);
  XLLM_CONFIG_ASSIGN_FROM_JSON(static_kernel_cache_dir);
  XLLM_CONFIG_ASSIGN_FROM_JSON(disable_graph_warmup);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_graph_mm_encoder);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_encoder_graph_capture_shapes);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_graph_double_buffer);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_graph_mode_decode_no_padding);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_prefill_piecewise_graph);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_graph_vmm_pool);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_tokens_for_graph_mode);
  XLLM_CONFIG_ASSIGN_FROM_JSON(acl_graph_decode_batch_size_limit);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_shm);
  XLLM_CONFIG_ASSIGN_FROM_JSON(use_contiguous_input_buffer);
  XLLM_CONFIG_ASSIGN_FROM_JSON(input_shm_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(output_shm_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(random_seed);
  enable_torch_compile(json.value_or<bool>(/*key=*/"enable_torch_compile",
                                           enable_torch_compile()));
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_fia_decode);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_dsa_multi_stream);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_attn_dp_weight_sharding);
}

void ExecutionConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const ExecutionConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, extension_impl);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_graph);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_static_kernel);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, static_kernel_cache_dir);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, disable_graph_warmup);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_graph_mm_encoder);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_encoder_graph_capture_shapes);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_graph_double_buffer);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_graph_mode_decode_no_padding);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_prefill_piecewise_graph);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_graph_vmm_pool);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_tokens_for_graph_mode);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, acl_graph_decode_batch_size_limit);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_shm);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, use_contiguous_input_buffer);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, input_shm_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, output_shm_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, random_seed);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_torch_compile);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_fia_decode);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_dsa_multi_stream);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_attn_dp_weight_sharding);
}

void ExecutionConfig::validate_python_graph_dp(int32_t dp_size,
                                               bool enable_torch_compile) {
  CHECK(dp_size <= 1 || !enable_torch_compile)
      << "Python data parallel execution does not support torch.compile";
}

void ExecutionConfig::validate_python_graph_model(std::string_view model_type,
                                                  int32_t layerwise_split_size,
                                                  bool enable_graph,
                                                  bool enable_torch_compile) {
  CHECK(!enable_torch_compile || !Platform::is_npu() ||
        model_type != "glm_moe_dsa_mtp")
      << "Python NPU GLM MTP does not support torch.compile";
  if (layerwise_split_size > 1) {
    CHECK_EQ(model_type, "glm_moe_dsa")
        << "Python layerwise split is supported only for GLM5.2.";
    CHECK(!enable_graph && !enable_torch_compile)
        << "Python GLM5.2 layerwise split requires eager execution.";
  }
}

ExecutionConfig& ExecutionConfig::get_instance() {
  static ExecutionConfig config;
  return config;
}

void ExecutionConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  CHECK(!enable_graph() || !enable_torch_compile())
      << "enable_graph and enable_torch_compile cannot be enabled together";
  CHECK(!enable_static_kernel() || enable_graph())
      << "Static Kernel requires --enable_graph=true";
#if !defined(USE_NPU)
  CHECK(!enable_static_kernel()) << "Static Kernel requires an NPU build";
#endif
}

}  // namespace xllm
