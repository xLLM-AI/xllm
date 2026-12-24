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

#include <string_view>
#include <unordered_set>

namespace xllm {

inline bool is_deepseek_v3_family(std::string_view model_type) {
  return model_type == "deepseek_v3" || model_type == "deepseek_v3_mtp";
}

inline constexpr std::string_view kDeepseekV41DSparkModelType =
    "deepseek_v41_dspark";

inline bool is_deepseek_v41_family(std::string_view model_type) {
  return model_type == "deepseek_v41" ||
         model_type == kDeepseekV41DSparkModelType;
}

// V4.1 uses source-layer C1/C2 tables instead of the V4 C4/C128 layout.
inline bool uses_deepseek_v4_cache_layout(std::string_view model_type) {
  return model_type == "deepseek_v4" || model_type == "deepseek_v4_dspark" ||
         model_type == "deepseek_v4_mtp";
}

inline bool is_deepseek_v4_family(std::string_view model_type) {
  return uses_deepseek_v4_cache_layout(model_type) ||
         is_deepseek_v41_family(model_type);
}

inline bool is_glm5_2_family(std::string_view model_type) {
  return model_type == "glm_moe_dsa" || model_type == "glm_moe_dsa_mtp";
}

inline bool is_glm5_next_family(std::string_view model_type) {
  return model_type == "glm5_next" || model_type == "glm5_3_flash" ||
         model_type == "glm5_next_mtp";
}

inline bool is_glm5_next_target_model_type(std::string_view model_type) {
  return model_type == "glm5_3_flash" || model_type == "glm5_next" ||
         model_type == "glm5_next_text";
}

inline bool is_npu_python_cp_model_type(std::string_view model_type) {
  return model_type == "qwen3" || model_type == "glm_moe_dsa" ||
         model_type == "deepseek_v4" || model_type == "glm_loop" ||
         is_glm5_next_target_model_type(model_type);
}

inline bool is_qwen3_5_moe_family(std::string_view model_type) {
  return model_type == "qwen3_5_moe" || model_type == "qwen3_5_moe_text";
}

inline bool is_qwen3_5_target_model_type(std::string_view model_type) {
  return model_type == "qwen3_5" || model_type == "qwen3_5_text" ||
         is_qwen3_5_moe_family(model_type);
}

inline bool is_qwen3_5_mtp_model_type(std::string_view model_type) {
  return model_type == "qwen3_5_mtp" || model_type == "qwen3_5_moe_mtp";
}

inline bool is_qwen4_moe_family(std::string_view model_type) {
  return model_type == "qwen4_moe" || model_type == "qwen4_moe_text";
}

inline bool supports_recurrent_partition(std::string_view model_type) {
  return model_type == "qwen3_next" ||
         is_qwen3_5_target_model_type(model_type) ||
         is_qwen4_moe_family(model_type) || is_glm5_next_family(model_type) ||
         model_type == "glm5_next_text";
}

inline bool is_mla_model_type(std::string_view model_type) {
  static const std::unordered_set<std::string_view> kMlaModelTypeSet = {
      "deepseek_v2",
      "deepseek_v3",
      "deepseek_v32",
      "deepseek_v3_mtp",
      "deepseek_v32_mtp",
      "kimi_k2",
      "kimi_k25",
      "glm4_moe_lite",
      "glm_moe_dsa",  // glm5 model type
      "glm_moe_dsa_mtp",
      "glm_loop",
      "glm_loop_mtp",
      "glm5_dspark",    // Dense MLA DSpark draft; no sparse indexer.
      "glm5_next",      // GLM-5.3-Flash (absorbed MLA, NoPE, kv_lora=512)
      "glm5_3_flash",   // GLM-5.3-Flash public alias
      "glm5_next_mtp",  // GLM-5.3-Flash MTP draft (same absorbed-MLA attention)
  };
  return kMlaModelTypeSet.contains(model_type);
}

}  // namespace xllm

namespace xllm::util {

// SFA C8: packed [int8 nope | bf16 rope | fp32 scale] KV cache. Currently only
// GLM-5.2 (glm_moe_dsa) drives the packed 656B write/read pipeline.
inline bool supports_mla_kv_cache_quant(std::string_view model_type) {
  return is_glm5_2_family(model_type);
}

// The packed 656B layout is implemented on NPU only. Gating the build here
// rather than at each consumer is what lets every caller read this flat: on a
// non-NPU build the predicate is unconditionally false, so a caller that
// eagerly forwards it into KVCacheCapacity / KVCacheCreateOptions can never
// push a packed shape at a backend that has no write or read kernel for it.
// If the layout ever lands on another backend, flip this single gate and every
// consumer follows.
inline bool enable_mla_packed_c8(bool enable_kv_cache_quant,
                                 std::string_view model_type) {
#if defined(USE_NPU)
  return enable_kv_cache_quant && supports_mla_kv_cache_quant(model_type);
#else
  (void)enable_kv_cache_quant;
  (void)model_type;
  return false;
#endif
}

// Shared message for the three sites that reject non-MLU KV-cache quant. Kept
// as one string so the sites cannot drift apart.
inline constexpr const char* kNonMluKvCacheQuantRejectMsg =
    "KV cache quantization on non-MLU backends only supports GLM-5.2 "
    "MLA SFA C8 (model_type=glm_moe_dsa).";

}  // namespace xllm::util
