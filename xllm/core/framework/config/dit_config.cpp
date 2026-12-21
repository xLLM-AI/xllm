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
#include <optional>

#include "cache_dit.pb.h"
#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_int32(max_requests_per_batch, 1, "Max number of request per batch.");

DEFINE_bool(enable_cache_dit,
            false,
            "Enable optional Cache-DiT for Python MiniMax-H3 and Wan I2V eager "
            "execution.");
DEFINE_string(cache_dit_config,
              "",
              "JSON file containing Cache-DiT parameter overrides.");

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

DEFINE_uint64(dit_video_conditioning_cache_mib,
              256,
              "Video conditioning cache in MiB per shared worker or host "
              "encoder (0 disables reuse)");
DEFINE_int32(dit_video_max_jobs, 64, "Maximum video jobs retained per server");
DEFINE_int32(dit_video_inputs_mib,
             1024,
             "Per-server video input budget in MiB");
DEFINE_int32(dit_video_results_mib, 1024, "Per-server MP4 budget in MiB");
DEFINE_int32(dit_video_ttl_s,
             3600,
             "Retention of finished video jobs in seconds");
DEFINE_string(dit_video_encoder_device,
              "",
              "Video prompt encoder device: cpu, npu:N or shared (empty "
              "disables raw prompts)");
DEFINE_string(dit_video_encoder_parallel,
              "auto",
              "Shared encoder strategy: auto, fold, tp, replicate or dp");
DEFINE_string(dit_video_encoder_offload,
              "auto",
              "Shared encoder CPU offload: auto, always or never");
DEFINE_string(dit_h3_task_type,
              "fl2va",
              "MiniMax-H3 task type: fl2va or ref2va.");

DEFINE_string(dit_online_quantization,
              "none",
              "Online quantization for DiT weights: none or w8a8_dynamic. "
              "w8a8_dynamic loads a floating-point checkpoint for Python "
              "MiniMax-H3 or Wan2.1 I2V on Ascend NPU.");

DEFINE_string(dit_vae_decode_dtype,
              "fp32",
              "Video VAE decode precision: fp32 (default), bf16 for Python "
              "Wan I2V, or fp16 for Python MiniMax-H3 on NPU without decoder "
              "partitioning. Wan encoding stays fp32.");

DEFINE_bool(dit_minimax_h3_rainfusion_enabled,
            false,
            "Enable Python MiniMax-H3 RainFusion with TileLang. T2VA uses "
            "the FL2VA topology on Ascend A2 or A3 without keyframes. "
            "Ref2VA requires TP2/SP8/VAE16 on A3 or "
            "TP2/SP2/VAE4, TP2/SP4/VAE8, TP4/SP2/VAE8 or TP8/SP1/VAE8 "
            "on Ascend 910B2; an "
            "unmet topology fails model creation. Defaults to the "
            "sparse-middle-steps policy on zero-based steps [8, 36) of an "
            "eligible 50-step request; unsupported geometries or step counts "
            "use dense attention.");

DEFINE_bool(dit_minimax_h3_rainfusion_wide,
            false,
            "Extend enabled T2VA RainFusion to steps [4, 46) instead of "
            "[8, 36). This can reduce generation quality.");

DEFINE_bool(dit_minimax_h3_vae_decoder_partition,
            false,
            "Partition MiniMax-H3 video VAE decoder blocks between TP2 peers "
            "on A3 Ref2VA with TP2, SP8 and VAE16.");

DEFINE_bool(dit_minimax_h3_video_vae_fp16,
            false,
            "Deprecated alias for dit_vae_decode_dtype: true selects fp16, "
            "false selects fp32.");

DEFINE_int64(dit_generation_image_area_max,
             0,
             "Maximum allowed image area (width * height) for image generation "
             "requests. If set to 0, there is no limit.");
// --- dit vae tiling ---

DEFINE_bool(dit_enable_vae_tiling,
            false,
            "Enable VAE tiling for Qwen Image Edit and Edit Plus.");

DEFINE_int64(dit_vae_image_size,
             1048576,
             "Target pixel area per VAE reference image for Qwen Image Edit "
             "and Edit Plus.");

DEFINE_bool(dit_sparse_attention_enabled,
            false,
            "Enable MindIE-SD RainFusion for Python Wan2.1 I2V.");

DEFINE_double(dit_sparse_attention_sparsity,
              0.5,
              "Sparse attention sparsity ratio in [0.0, 1.0). 0.0 = dense "
              "attention, 0.5 = drop 50 percent blocks.");

DEFINE_int64(dit_sparse_attention_pool_size,
             128,
             "Wan2.1 RainFusion requires 128-token blocks.");

DEFINE_int64(dit_sparse_attention_sparse_start_step,
             0,
             "Sparse attention step index to start sparse attention. "
             "Steps before this use dense attention.");

DEFINE_string(dit_sparse_attention_version,
              "rain_fusion",
              "Wan2.1 MindIE-SD backend. 'rain_fusion' selects rf_v2 and "
              "'sparse_attention' selects rf_v3.");

DEFINE_int64(dit_sparse_attention_mask_refresh_steps,
             1,
             "Wan2.1 RainFusion recomputes the mask on every call. Must be 1.");

DEFINE_int32(
    max_sequence_length,
    0,
    "Max sequence length for Flux2 text encoder tokenizer. 0 means disabled.");

namespace xllm {
namespace {

constexpr char kVaeDecodeDtype[] = "dit_vae_decode_dtype";
constexpr char kLegacyVideoFp16[] = "dit_minimax_h3_video_vae_fp16";

std::string resolve_legacy_video_dtype(
    bool fp16,
    const std::optional<std::string>& dtype) {
  const char* mapped = fp16 ? "fp16" : "fp32";
  CHECK(!dtype || *dtype == mapped)
      << "Conflicting " << kVaeDecodeDtype << "=" << *dtype << " and "
      << kLegacyVideoFp16 << "=" << std::boolalpha << fp16;
  LOG(WARNING) << kLegacyVideoFp16 << " is deprecated. Use " << kVaeDecodeDtype
               << "=" << mapped << " instead.";
  return mapped;
}

std::optional<std::string> parse_vae_decode_dtype(const JsonReader& json) {
  std::optional<std::string> dtype;
  if (const auto* value = json.resolve(kVaeDecodeDtype)) {
    CHECK(value->is_string()) << kVaeDecodeDtype << " must be a JSON string";
    dtype = value->get<std::string>();
  }
  if (const auto* legacy = json.resolve(kLegacyVideoFp16)) {
    CHECK(legacy->is_boolean())
        << kLegacyVideoFp16 << " must be a JSON boolean";
    return resolve_legacy_video_dtype(legacy->get<bool>(), dtype);
  }
  return dtype;
}

}  // namespace

void DiTConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_requests_per_batch);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_cache_dit);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(cache_dit_config);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sp_communication_overlap);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_debug_print);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_laser_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_h3_task_type);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_max_jobs);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_inputs_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_results_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_ttl_s);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_encoder_device);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_encoder_parallel);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_encoder_offload);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_conditioning_cache_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_online_quantization);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_vae_decode_dtype);
  const auto legacy = google::GetCommandLineFlagInfoOrDie(kLegacyVideoFp16);
  if (!legacy.is_default) {
    const auto dtype = config::is_flag_specified(kVaeDecodeDtype)
                           ? std::make_optional(dit_vae_decode_dtype())
                           : std::nullopt;
    dit_vae_decode_dtype(
        resolve_legacy_video_dtype(legacy.current_value == "true", dtype));
  }
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_minimax_h3_rainfusion_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_minimax_h3_rainfusion_wide);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_minimax_h3_vae_decoder_partition);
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
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_cache_dit);
  XLLM_CONFIG_ASSIGN_FROM_JSON(cache_dit_config);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sp_communication_overlap);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_debug_print);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_laser_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_h3_task_type);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_max_jobs);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_inputs_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_results_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_ttl_s);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_encoder_device);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_encoder_parallel);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_encoder_offload);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_conditioning_cache_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_online_quantization);
  // Validate both JSON keys together before applying CLI precedence. Writing
  // JSON back to gflags would make it look like explicit CLI input.
  const auto dtype = parse_vae_decode_dtype(json);
  if (dtype && !config::is_flag_specified(kVaeDecodeDtype) &&
      !config::is_flag_specified(kLegacyVideoFp16)) {
    dit_vae_decode_dtype(*dtype);
  }
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_minimax_h3_rainfusion_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_minimax_h3_rainfusion_wide);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_minimax_h3_vae_decoder_partition);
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
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sp_communication_overlap);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_debug_print);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_laser_attention_enabled);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_h3_task_type);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_max_jobs);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_inputs_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_results_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_ttl_s);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_encoder_device);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_encoder_parallel);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_encoder_offload);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_conditioning_cache_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_online_quantization);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_vae_decode_dtype);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_minimax_h3_rainfusion_enabled);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_minimax_h3_rainfusion_wide);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_minimax_h3_vae_decoder_partition);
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

int32_t DiTConfig::encoder_group_size(int32_t world, int32_t text_tp) const {
  const auto& mode = dit_video_encoder_parallel();
  if (mode == "fold") {
    return world;
  }
  return text_tp;
}

bool DiTConfig::w8a8_dynamic_enabled() const {
  return dit_online_quantization() == "w8a8_dynamic";
}

void DiTConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  CHECK_GT(dit_video_max_jobs(), 0);
  CHECK_GT(dit_video_inputs_mib(), 0);
  CHECK_GT(dit_video_results_mib(), 0);
  CHECK_GT(dit_video_ttl_s(), 0);
  const auto& offload = dit_video_encoder_offload();
  CHECK(offload == "auto" || (dit_video_encoder_device() == "shared" &&
                              (offload == "always" || offload == "never")))
      << "Expected auto or a shared encoder offload policy (always, never)";
  const auto& mode = dit_video_encoder_parallel();
  CHECK(mode == "auto" || (dit_video_encoder_device() == "shared" &&
                           (mode == "fold" || mode == "tp" ||
                            mode == "replicate" || mode == "dp")))
      << "Expected auto or a shared encoder strategy (fold, tp, replicate, dp)";
  CHECK(dit_online_quantization() == "none" || w8a8_dynamic_enabled())
      << "Invalid dit_online_quantization: " << dit_online_quantization()
      << ". Expected none or w8a8_dynamic.";
  const std::string& dtype = dit_vae_decode_dtype();
  CHECK(dtype == "fp32" || dtype == "bf16" || dtype == "fp16")
      << "Invalid dit_vae_decode_dtype: " << dtype
      << ". Expected fp32, bf16 or fp16.";
  CHECK(dtype != "fp16" || !dit_minimax_h3_vae_decoder_partition())
      << "dit_vae_decode_dtype=fp16 is incompatible with "
         "dit_minimax_h3_vae_decoder_partition";
  if (dit_minimax_h3_rainfusion_wide()) {
    CHECK(dit_minimax_h3_rainfusion_enabled() && dit_h3_task_type() == "fl2va")
        << "dit_minimax_h3_rainfusion_wide requires enabled T2VA RainFusion";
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
