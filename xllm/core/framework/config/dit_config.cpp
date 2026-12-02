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

#include "core/framework/config/dit_config.h"

#include <glog/logging.h>
#include <google/protobuf/util/json_util.h>

#include <fstream>
#include <iterator>

#include "cache_dit.pb.h"
#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_int32(max_requests_per_batch, 1, "Max number of request per batch.");

DEFINE_bool(enable_cache_dit,
            false,
            "Enable optional Cache-DiT for Python MiniMax-H3 and Wan2.1 eager "
            "execution.");
DEFINE_string(cache_dit_config,
              "",
              "JSON file containing Cache-DiT parameter overrides.");

DEFINE_string(dit_cache_policy,
              "TaylorSeer",
              "The policy of dit cache(e.g. None, FBCache, TaylorSeer, "
              "FBCacheTaylorSeer, ResidualCache).");

DEFINE_int64(dit_cache_warmup_steps, 0, "The number of warmup steps.");

DEFINE_int64(dit_cache_n_derivatives,
             3,
             "The number of derivatives to use in TaylorSeer.");

DEFINE_int64(dit_cache_skip_interval_steps,
             3,
             "The interval steps to skip for derivative calculation.");

DEFINE_double(dit_cache_residual_diff_threshold,
              0.09,
              "The residual difference threshold for cache reuse.");

DEFINE_int64(dit_cache_start_steps,
             5,
             "The number of steps to skip at the start");

DEFINE_int64(dit_cache_end_steps, 5, "The number of steps to skip at the end.");

DEFINE_int64(dit_cache_start_blocks,
             5,
             "The number of blocks to skip at the start.");

DEFINE_int64(dit_cache_end_blocks,
             5,
             "The number of blocks to skip at the end.");

DEFINE_bool(dit_sp_communication_overlap,
            true,
            "Communication & Computation overlap for sequence parallel");

DEFINE_bool(dit_debug_print,
            false,
            "whether print the debug info for dit models");

DEFINE_bool(dit_laser_attention_enabled,
            false,
            "whether to use the laser attention kernel (MindIE-SD, tuned for "
            "Wan2.2) in place of npu_fusion_attention for DiT attention.");

DEFINE_string(dit_h3_task_type,
              "fl2va",
              "MiniMax-H3 task type: fl2va or ref2va.");

DEFINE_bool(dit_minimax_h3_video_vae_fp16,
            false,
            "Use FP16 autocast for the Python MiniMax-H3 video VAE on NPU.");

DEFINE_int64(dit_generation_image_area_max,
             0,
             "Maximum allowed image area (width * height) for image generation "
             "requests. If set to 0, there is no limit.");
// --- dit vae tiling ---

DEFINE_bool(
    dit_enable_vae_tiling,
    false,
    "whether enable vae tiling, currently only support qwen-image-edit-plus");

DEFINE_int64(
    dit_vae_image_size,
    1048576,
    "Qwen Image Edit Plus VAE image size used to calculate dimensions.");

DEFINE_bool(dit_sparse_attention_enabled,
            false,
            "Enable block-wise sparse attention / RainFusion for WAN.");

DEFINE_double(dit_sparse_attention_sparsity,
              0.5,
              "Sparse attention sparsity ratio in [0.0, 1.0). 0.0 = dense "
              "attention, 0.5 = drop 50 percent blocks.");

DEFINE_int64(
    dit_sparse_attention_pool_size,
    128,
    "Sparse attention pooling window size for block-wise mask generation.");

DEFINE_int64(dit_sparse_attention_sparse_start_step,
             0,
             "Sparse attention step index to start sparse attention. "
             "Steps before this use dense attention.");

DEFINE_string(
    dit_sparse_attention_version,
    "rain_fusion",
    "Sparse attention version: 'rain_fusion' (frame-pairing + "
    "aclnnRainFusionAttention) or 'sparse_attention' (block-decompose + "
    "aclnnBlockSparseAttention).");

DEFINE_int64(dit_sparse_attention_mask_refresh_steps,
             1,
             "Sparse attention: recompute block sparse mask every N diffusion "
             "steps. 1 = every step (default), higher = reuse mask longer.");

DEFINE_int32(
    max_sequence_length,
    0,
    "Max sequence length for Flux2 text encoder tokenizer. 0 means disabled.");

namespace xllm {

void DiTConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_requests_per_batch);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_policy);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_cache_dit);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(cache_dit_config);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_warmup_steps);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_n_derivatives);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_skip_interval_steps);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_residual_diff_threshold);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_start_steps);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_end_steps);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_start_blocks);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_cache_end_blocks);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sp_communication_overlap);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_debug_print);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_laser_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_h3_task_type);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_minimax_h3_video_vae_fp16);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_generation_image_area_max);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_vae_image_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_enable_vae_tiling);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_sparsity);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_sparse_start_step);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_version);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_mask_refresh_steps);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_sequence_length);
}

void DiTConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_requests_per_batch);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_policy);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_cache_dit);
  XLLM_CONFIG_ASSIGN_FROM_JSON(cache_dit_config);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_warmup_steps);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_n_derivatives);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_skip_interval_steps);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_residual_diff_threshold);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_start_steps);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_end_steps);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_start_blocks);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_cache_end_blocks);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sp_communication_overlap);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_debug_print);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_laser_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_h3_task_type);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_minimax_h3_video_vae_fp16);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_generation_image_area_max);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_vae_image_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_enable_vae_tiling);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_sparsity);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_sparse_start_step);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_version);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_mask_refresh_steps);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_sequence_length);
}

void DiTConfig::append_config_json(nlohmann::ordered_json& config_json) const {
  const DiTConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_requests_per_batch);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_cache_dit);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, cache_dit_config);
  // H3 treats an omitted policy as None, so preserve explicit default choices.
  const auto& json_config = config::get_parsed_json_config();
  if (dit_cache_policy() != default_config.dit_cache_policy() ||
      config::is_flag_specified("dit_cache_policy") ||
      (json_config &&
       json_config->value<std::string>("dit_cache_policy").has_value())) {
    config_json["dit_cache_policy"] = dit_cache_policy();
  }
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_warmup_steps);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_n_derivatives);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_skip_interval_steps);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_residual_diff_threshold);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_start_steps);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_end_steps);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_start_blocks);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_cache_end_blocks);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sp_communication_overlap);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_debug_print);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_laser_attention_enabled);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_h3_task_type);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_minimax_h3_video_vae_fp16);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_generation_image_area_max);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_vae_image_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_enable_vae_tiling);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_enabled);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_sparsity);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_pool_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_sparse_start_step);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_version);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_mask_refresh_steps);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_sequence_length);
}

DiTConfig& DiTConfig::get_instance() {
  static DiTConfig config;
  return config;
}

void DiTConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  if (!cache_dit_config().empty()) {
    std::ifstream file(cache_dit_config());
    CHECK(file.is_open()) << "Cannot open Cache-DiT config: "
                          << cache_dit_config();
    const std::string contents((std::istreambuf_iterator<char>(file)), {});
    proto::CacheDiTParams overrides;
    const auto status =
        google::protobuf::util::JsonStringToMessage(contents, &overrides);
    CHECK(status.ok()) << "Invalid Cache-DiT config: " << status.ToString();
    cache_dit_params_.merge_from_proto(overrides);
  }
  if (enable_cache_dit()) {
    CHECK_GT(cache_dit_params_.fn_compute_blocks, 0)
        << "Cache-DiT 1.5.1 requires Fn_compute_blocks >= 1";
  }
  CHECK(cache_dit_params_.validation_error().empty())
      << cache_dit_params_.validation_error();
}

}  // namespace xllm
