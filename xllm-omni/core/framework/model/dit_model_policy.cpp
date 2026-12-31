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

#include "xllm-omni/core/framework/model/dit_model_policy.h"

#include <absl/strings/str_join.h>
#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"
#include "xllm-omni/core/framework/parallel_state/dit_parallel_args.h"
#include "xllm-omni/core/framework/parallel_state/minimax_h3_ref2va_topology.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/framework/config/load_config.h"
#include "xllm/core/framework/config/model_config.h"
#include "xllm/core/platform/platform.h"
#include "xllm/core/util/json_reader.h"
#include "xllm/core/util/tensor_helper.h"

namespace xllm_omni {

namespace {
std::optional<int32_t> minimax_h3_encoder_tp(const xllm::Options& options) {
  const auto& config = DiTConfig::get_instance();
  if (config.dit_video_encoder_device() != "shared" ||
      config.dit_video_encoder_parallel() != "auto") {
    return std::nullopt;
  }
  xllm::JsonReader reader;
  CHECK(reader.parse(options.model_path() + "/text_encoder/config.json"));
  const int32_t heads =
      reader.value_or<int32_t>("text_config.num_attention_heads", 0);
  const int32_t kv =
      reader.value_or<int32_t>("text_config.num_key_value_heads", heads);
  CHECK_GT(heads, 0);
  CHECK_GT(kv, 0);
  // Prefer one wide group: extra replicas compete with video latents for HBM.
  return std::gcd(options.nnodes(), std::gcd(heads, kv));
}

constexpr int32_t kWanSpatialCompressionRatio = 8;
constexpr int64_t kFluxLatentChannels = 16;
// An 8x VAE downsample times diffusers' 2x2 patch.
constexpr int64_t kFluxLatentUnit = 16;
constexpr int64_t kFluxTextWidth = 4096;
constexpr int64_t kFluxPooledWidth = 768;
constexpr int32_t kFluxMaxSequenceLength = 512;

// Every Python DiT pipeline runs one request at a time without graph capture.
void require_eager_single_request(const char* pipeline) {
  CHECK(!xllm::ExecutionConfig::get_instance().enable_graph() &&
        !xllm::LoadConfig::get_instance().enable_rolling_load())
      << pipeline << " requires eager execution without rolling load";
  CHECK_EQ(DiTConfig::get_instance().max_requests_per_batch(), 1);
}

void validate_flux_tp(const DiTModelContext& context, const char* pipeline) {
  require_eager_single_request(pipeline);
  const DiTConfig& config = DiTConfig::get_instance();
  const DiTParallelArgs& parallel = context.parallel;
  CHECK(!config.dit_laser_attention_enabled() &&
        !config.dit_sparse_attention_enabled())
      << pipeline << " requires dense attention";
  CHECK(parallel.world_size == parallel.sizes.tp && parallel.sizes.vae == 1 &&
        parallel.sizes.text_encoder_tp == 1 &&
        (parallel.sizes.tp == 1 || parallel.tp.get() != nullptr))
      << pipeline << " supports tensor parallelism only";
  CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
      << pipeline << " requires dense floating point weights";
}

void validate_flux2(const DiTModelContext& context) {
  validate_flux_tp(context, "FLUX.2");
}

void validate_flux3(const DiTModelContext& context) {
  validate_flux_tp(context, "FLUX.3");
}

const char* validate_flux3_request(const DiTRequestParams& params) {
  const auto& generation = params.generation_params;
  const auto& input = params.input_params;
  if (params.request_kind != DiTRequestKind::kImage ||
      generation.num_images_per_prompt != 1 || input.prompt.empty() ||
      !input.prompt_2.empty() || input.media_sources.size() != 0 ||
      !input.tensor_sources.entries().empty()) {
    return "FLUX.3 requires one caption and one output image";
  }
  if (generation.max_sequence_length < 1 ||
      generation.max_sequence_length > 8192) {
    return "FLUX.3 requires max_sequence_length between 1 and 8192";
  }
  if (generation.num_inference_steps > 1000 ||
      generation.height % kFluxLatentUnit != 0 ||
      generation.width % kFluxLatentUnit != 0) {
    return "FLUX.3 requires 16-aligned dimensions and at most 1000 "
           "steps";
  }
  if (!std::isfinite(generation.guidance_scale) ||
      generation.true_cfg_scale != 1.0f || !input.negative_prompt.empty() ||
      !input.negative_prompt_2.empty()) {
    return "FLUX.3 does not support true CFG or negative prompts";
  }
  return nullptr;
}

template <bool RequiresPromptEmbed>
const char* validate_flux2_request(const DiTRequestParams& params) {
  const auto& generation = params.generation_params;
  const auto& input = params.input_params;
  if (params.request_kind != DiTRequestKind::kImage ||
      generation.num_images_per_prompt != 1 ||
      input.media_sources.size() != 0) {
    return "Python FLUX.2 requires text-to-image input and one output image";
  }
  if (generation.num_inference_steps > 1000) {
    return "Python FLUX.2 supports at most 1000 inference steps";
  }
  // Each token contains a 2x2 patch after 8x VAE downsampling.
  constexpr int64_t kPatch = 16;
  if (generation.height % kPatch != 0 || generation.width % kPatch != 0 ||
      !std::isfinite(generation.guidance_scale)) {
    return "Python FLUX.2 requires 16-aligned dimensions and finite "
           "guidance_scale";
  }
  if (generation.true_cfg_scale != 1.0f || !input.negative_prompt.empty() ||
      !input.negative_prompt_2.empty()) {
    return "Python FLUX.2 does not support true CFG or negative prompts";
  }

  if constexpr (RequiresPromptEmbed) {
    // Mistral supplies the hidden states of layers 10, 20 and 30.
    const auto embed = input.tensor_sources.get("prompt_embed");
    if (!embed || !embed->is_floating_point() || embed->dim() != 3 ||
        embed->size(0) != 3 || embed->size(1) < 1 || embed->size(1) > 512 ||
        embed->size(2) != 5120) {
      return "Python FLUX.2 requires floating point prompt_embed [3, 1..512, "
             "5120]";
    }
  } else {
    if (generation.max_sequence_length < 1 ||
        generation.max_sequence_length > kFluxMaxSequenceLength) {
      return "Python FLUX.2 Klein requires max_sequence_length between 1 and "
             "512";
    }
    if (input.prompt.empty() || !input.prompt_2.empty()) {
      return "Python FLUX.2 Klein requires a single text prompt";
    }
  }
  for (const NamedTensor& source : input.tensor_sources.entries()) {
    if (RequiresPromptEmbed && source.name == "prompt_embed") {
      continue;
    }
    if (source.name != "latent") {
      return "Unsupported tensor source for Python FLUX.2";
    }
    const torch::Tensor& latent = source.tensor;
    if (!latent.is_floating_point() || latent.dim() != 3 ||
        latent.size(0) != 128 || latent.size(1) != generation.height / kPatch ||
        latent.size(2) != generation.width / kPatch) {
      return "Python FLUX.2 latent must be floating point [128, height/16, "
             "width/16]";
    }
  }
  return nullptr;
}

void validate_wan_i2v(const DiTModelContext& context) {
  const DiTConfig& config = DiTConfig::get_instance();
  const DiTParallelArgs& parallel = context.parallel;
  require_eager_single_request("Python Wan I2V");
  // A second transformer component is what tells Wan2.2 from Wan2.1.
  if (context.loader.has_component("transformer_2")) {
    CHECK(!config.dit_sparse_attention_enabled())
        << "Python Wan2.2 I2V requires dense attention";
    CHECK(!config.w8a8_dynamic_enabled() &&
          context.loader.get_quant_args("transformer").quant_method().empty() &&
          context.loader.get_quant_args("transformer_2").quant_method().empty())
        << "Python Wan2.2 I2V requires floating point weights for both experts";
  } else if (config.dit_sparse_attention_enabled()) {
    CHECK_EQ(config.dit_sparse_attention_pool_size(), 128)
        << "Python Wan RainFusion requires 128-token blocks";
    CHECK_EQ(config.dit_sparse_attention_mask_refresh_steps(), 1)
        << "Python Wan RainFusion recomputes the mask on each call";
  }
  CHECK(parallel.sizes.cfg == 1 && parallel.sizes.dp == 1 &&
        parallel.sizes.text_encoder_tp == 1)
      << "Python Wan I2V requires CFG1, DP1 and text encoder TP1";
  CHECK(parallel.sizes.vae == 1 || parallel.vae.get() != nullptr)
      << "Python Wan I2V requires a VAE group when vae_size > 1";
}

void validate_qwen_image_edit(const DiTModelContext& context) {
  require_eager_single_request("Python Qwen Image Edit");
  const DiTConfig& config = DiTConfig::get_instance();
  const DiTParallelArgs& parallel = context.parallel;
  CHECK(!config.dit_sparse_attention_enabled() &&
        !config.dit_laser_attention_enabled())
      << "Python Qwen Image Edit requires dense attention";
  CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
      << "Python Qwen Image Edit requires floating point weights";
  CHECK(parallel.sizes.cfg == 1 && parallel.sizes.dp == 1 &&
        parallel.sizes.text_encoder_tp == 1 && parallel.sizes.vae == 1)
      << "Python Qwen Image Edit requires CFG1, DP1, text encoder TP1 and VAE1";
  CHECK((parallel.sizes.tp == 1 || parallel.tp.get() != nullptr) &&
        (parallel.sizes.sp == 1 || parallel.sp.get() != nullptr))
      << "Python Qwen Image Edit requires the configured TP and SP groups";
}

void validate_minimax_h3_image(const DiTModelContext& context) {
  require_eager_single_request("MiniMax-H3-Image");
  const auto& parallel = context.parallel;
  CHECK_EQ(parallel.sizes.cfg, 1);
  CHECK_EQ(parallel.sizes.dp, 1);
  CHECK_EQ(parallel.sizes.vae, parallel.world_size)
      << "MiniMax-H3-Image distributes VAE tiles over all ranks";
  CHECK_EQ(parallel.sizes.text_encoder_tp, parallel.world_size)
      << "MiniMax-H3-Image uses all ranks for the Qwen3-VL encoder";
  CHECK((parallel.sizes.tp == 1 || parallel.tp != nullptr) &&
        (parallel.sizes.sp == 1 || parallel.sp != nullptr) &&
        (parallel.world_size == 1 ||
         (parallel.vae != nullptr && parallel.world != nullptr)))
      << "MiniMax-H3-Image requires the configured TP, SP and VAE groups";
  CHECK(!DiTConfig::get_instance().dit_sparse_attention_enabled())
      << "MiniMax-H3-Image requires dense attention";
  CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
      << "MiniMax-H3-Image requires floating point weights";
}

const char* validate_minimax_h3_image_request(const DiTRequestParams& params) {
  const auto& input = params.input_params;
  const auto& generation = params.generation_params;
  if (params.request_kind != DiTRequestKind::kImage ||
      generation.num_images_per_prompt != 1) {
    return "MiniMax-H3-Image generates one image per request";
  }
  if (generation.num_inference_steps != 6 ||
      generation.guidance_scale != 1.0f || generation.true_cfg_scale != 1.0f) {
    return "MiniMax-H3-Image requires six steps and "
           "guidance_scale=true_cfg_scale=1";
  }
  if (generation.max_sequence_length != 4096) {
    return "MiniMax-H3-Image uses max_sequence_length=4096";
  }
  // The driver transfers one FP32 RGB tensor before the API encodes the PNG.
  const auto& execution = xllm::ExecutionConfig::get_instance();
  if (execution.enable_shm()) {
    const uint64_t capacity = execution.output_shm_size() << 20;
    constexpr uint64_t kHeaderBytes = 4096;
    const uint64_t pixels =
        static_cast<uint64_t>(generation.width) * generation.height;
    if (capacity <= kHeaderBytes ||
        pixels > (capacity - kHeaderBytes) / (3 * sizeof(float))) {
      return "MiniMax-H3-Image output exceeds output_shm_size, increase it or "
             "disable SHM";
    }
  }
  if (input.tensor_sources.size() != 0 || !input.prompt_2.empty() ||
      !input.negative_prompt.empty() || !input.negative_prompt_2.empty()) {
    return "MiniMax-H3-Image accepts a single positive prompt and optional "
           "reference images";
  }
  if (input.media_sources.size() > 16) {
    return "MiniMax-H3-Image supports at most 16 reference images";
  }
  for (const auto& source : input.media_sources.entries()) {
    const auto& image = source.tensor;
    if (source.modality != "image" || image.dim() != 3 || image.size(0) != 3 ||
        image.scalar_type() != torch::kUInt8) {
      return "MiniMax-H3-Image requires RGB8 reference images in CHW layout";
    }
    const int64_t short_edge = std::min(image.size(1), image.size(2));
    if (short_edge < 32 ||
        std::max(image.size(1), image.size(2)) > 8 * short_edge) {
      return "MiniMax-H3-Image references need a short edge of at least 32 "
             "pixels and an aspect ratio within 8:1";
    }
  }
  return nullptr;
}

void validate_minimax_h3(const DiTModelContext& context) {
  const DiTConfig& config = DiTConfig::get_instance();
  const DiTParallelArgs& parallel = context.parallel;
  const std::string& task_type = config.dit_h3_task_type();
  const bool ref2va = task_type == "ref2va";
  CHECK(!ref2va || !config.dit_laser_attention_enabled())
      << "Python MiniMax-H3 Ref2VA requires dit_laser_attention_enabled=false";
  CHECK(!config.dit_sparse_attention_enabled())
      << "Python MiniMax-H3 requires dense attention";
  require_eager_single_request("Python MiniMax-H3");
  MiniMaxH3Ref2VATarget ref2va_target = MiniMaxH3Ref2VATarget::DISABLED;
  if (ref2va) {
    if (xllm::Platform::is_ascend_a3()) {
      ref2va_target = MiniMaxH3Ref2VATarget::ASCEND_A3;
    } else if (xllm::Platform::is_ascend_a2()) {
      ref2va_target = MiniMaxH3Ref2VATarget::ASCEND_910B2;
    } else {
      ref2va_target = MiniMaxH3Ref2VATarget::UNSUPPORTED;
    }
  }
  if (const char* error = minimax_h3_ref2va_topology_reject_reason(
          ref2va_target, parallel, config)) {
    LOG(FATAL) << error;
  }
  if (!ref2va) {
    const int32_t world_size = parallel.world_size;
    CHECK(task_type == "fl2va" && (world_size == 4 || world_size == 8) &&
          parallel.sizes.vae == world_size && parallel.sizes.cfg == 1 &&
          parallel.sizes.dp == 1)
        << "Python MiniMax-H3 FL2VA requires 4 or 8 ranks, with TP*SP=world, "
           "VAE=world, CFG1 and DP1";
  }
  CHECK((parallel.sizes.tp == 1 || parallel.tp.get() != nullptr) &&
        (parallel.sizes.sp == 1 || parallel.sp.get() != nullptr) &&
        parallel.vae.get() != nullptr)
      << "Python MiniMax-H3 requires the configured TP, SP and VAE groups";
}

int64_t flux_cache_blocks(const xllm::Options& options) {
  xllm::JsonReader reader;
  CHECK(reader.parse(options.model_path() + "/transformer/config.json"));
  const int32_t joint = reader.value_or<int32_t>("num_layers", 19);
  const int32_t single = reader.value_or<int32_t>("num_single_layers", 38);
  CHECK_GE(joint, 0);
  CHECK_GE(single, 0);
  return static_cast<int64_t>(joint) + single;
}

void validate_flux(const DiTModelContext& context) {
  const DiTConfig& config = DiTConfig::get_instance();
  CHECK(!config.dit_laser_attention_enabled())
      << "Python FLUX.1 requires dit_laser_attention_enabled=false";
  CHECK(!config.dit_sparse_attention_enabled())
      << "Python FLUX.1 requires dense attention";
  require_eager_single_request("Python FLUX.1");
  CHECK_EQ(context.parallel.world_size, 1) << "Python FLUX.1 requires one rank";
  CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
      << "Python FLUX.1 requires dense floating point weights";
}

const char* validate_wan_i2v_request(const DiTRequestParams& params) {
  const auto& generation = params.generation_params;
  const auto& media = params.input_params.media_sources;
  if (params.request_kind != DiTRequestKind::kVideo ||
      generation.num_videos_per_prompt != 1 || media.size() != 1 ||
      media.at(0).name != "image" || media.at(0).modality != "image") {
    return "Python Wan I2V requires one image and one output video per "
           "request";
  }
  const auto& image = media.at(0).tensor;
  if (image.dim() != 3 || image.size(0) != 3 ||
      image.scalar_type() != torch::kUInt8) {
    return "Python Wan I2V requires an RGB8 image in CHW layout";
  }
  if (generation.height <= 0 || generation.width <= 0 ||
      generation.height % 16 != 0 || generation.width % 16 != 0 ||
      generation.num_frames <= 0 || generation.num_inference_steps <= 0 ||
      generation.max_sequence_length != 512 ||
      !std::isfinite(generation.guidance_scale) ||
      !std::isfinite(generation.flow_shift) || generation.flow_shift <= 0.0f) {
    return "Python Wan I2V requires positive 16-aligned dimensions, frames, "
           "steps and flow_shift, finite guidance_scale, and "
           "max_sequence_length=512";
  }
  if (!std::isfinite(generation.guidance_scale_2) ||
      !(generation.boundary_ratio >= 0.0f &&
        generation.boundary_ratio <= 1.0f)) {
    return "Python Wan I2V requires finite guidance_scale_2 and boundary_ratio "
           "in [0, 1]";
  }
  for (const NamedTensor& source :
       params.input_params.tensor_sources.entries()) {
    const auto& tensor = source.tensor;
    if (source.name == "prompt_embed" ||
        source.name == "negative_prompt_embed") {
      if (tensor.dim() != 2 || tensor.size(0) != 512 ||
          tensor.size(1) != 4096 || !tensor.is_floating_point()) {
        return "Python Wan I2V text embeddings must be floating point [512, "
               "4096]";
      }
    } else if (source.name == "latent") {
      if (tensor.dim() != 4 || tensor.size(0) != 16 ||
          tensor.size(1) != generation.num_frames / 4 + 1 ||
          tensor.size(2) != generation.height / kWanSpatialCompressionRatio ||
          tensor.size(3) != generation.width / kWanSpatialCompressionRatio ||
          !tensor.is_floating_point()) {
        return "Python Wan I2V latent must match [16, frames/4+1, height/8, "
               "width/8]";
      }
    } else {
      return "Unsupported tensor source for Python Wan I2V";
    }
  }
  return nullptr;
}

template <bool AllowMultipleImages>
const char* validate_qwen_image_edit_request(const DiTRequestParams& params) {
  const auto& media = params.input_params.media_sources;
  if (params.request_kind != DiTRequestKind::kImage ||
      (AllowMultipleImages ? media.size() == 0 : media.size() != 1)) {
    return AllowMultipleImages
               ? "Python Qwen Image Edit Plus requires one or more input images"
               : "Python Qwen Image Edit requires exactly one input image";
  }
  for (const auto& source : media.entries()) {
    const auto& image = source.tensor;
    if (source.modality != "image" || image.dim() != 3 || image.size(0) != 3 ||
        image.scalar_type() != torch::kUInt8) {
      return "Python Qwen Image Edit requires RGB8 images in CHW layout";
    }
  }
  const auto& generation = params.generation_params;
  if (generation.height % 16 != 0 || generation.width % 16 != 0 ||
      !std::isfinite(generation.true_cfg_scale)) {
    return "Python Qwen Image Edit requires 16-aligned dimensions and a "
           "finite true_cfg_scale";
  }
  for (const NamedTensor& source :
       params.input_params.tensor_sources.entries()) {
    const auto& tensor = source.tensor;
    if (source.name == "prompt_embed" ||
        source.name == "negative_prompt_embed") {
      if (tensor.dim() != 2 || tensor.size(0) == 0 || tensor.size(1) != 3584 ||
          !tensor.is_floating_point()) {
        return "Python Qwen Image Edit requires floating point [L, 3584] "
               "prompt embeddings";
      }
    } else if (source.name == "latent") {
      const int64_t tokens = static_cast<int64_t>(generation.height / 16) *
                             (generation.width / 16);
      if (generation.num_images_per_prompt != 1 || tensor.dim() != 2 ||
          tensor.size(0) != tokens || tensor.size(1) != 64 ||
          !tensor.is_floating_point()) {
        return "Python Qwen Image Edit requires a single floating point "
               "packed latent [height/16 * width/16, 64]";
      }
    } else {
      return "Unsupported tensor source for Python Qwen Image Edit";
    }
  }
  return nullptr;
}

const char* validate_python_minimax_h3_generation(
    const DiTGenerationParams& generation) {
  if (generation.audio_sampling_rate != 32000) {
    return "Python MiniMax-H3 requires 32 kHz audio";
  }
  // The model policy also applies when the served model ID is an alias.
  return minimax_h3_generation_reject_reason(generation);
}

const char* validate_minimax_h3_prompt_embed(const DiTRequestParams& params,
                                             bool ref2va) {
  const bool shared = params.input_params.encoder_inputs.size() > 0;
  const auto source =
      shared
          ? params.input_params.encoder_inputs.get_named_tensor("input_ids")
          : params.input_params.tensor_sources.get_named_tensor("prompt_embed");
  if (!source.has_value()) {
    return "Python MiniMax-H3 requires prompt_embed from the H3 encoder";
  }
  const auto& embedding = source->get().tensor;
  if (shared) {
    if (!params.control || embedding.dim() != 2 || embedding.size(0) != 1 ||
        embedding.size(1) == 0 || embedding.scalar_type() != torch::kLong) {
      return "Expected H3 encoder input_ids with shape [1, L]";
    }
  } else if (embedding.dim() != 2 || embedding.size(0) == 0 ||
             embedding.size(1) != 5120 || !embedding.is_floating_point()) {
    return "Python MiniMax-H3 requires a floating point [L, 5120] prompt_embed";
  }
  const auto* tags = xllm::get_tensor_parameter<std::vector<int64_t>>(
      source->get().parameters, "prompt_token_tags");
  if (tags == nullptr ||
      tags->size() != static_cast<size_t>(embedding.size(shared ? 1 : 0)) ||
      !std::all_of(tags->begin(), tags->end(), [](int64_t tag) {
        return tag == 0 || tag == 1;
      })) {
    return "Python MiniMax-H3 requires L prompt_token_tags with only "
           "video/text tags";
  }
  if (!ref2va) {
    const bool has_keyframes =
        !params.input_params.media_sources.entries().empty();
    const bool has_video_tags =
        std::find(tags->begin(), tags->end(), 0) != tags->end();
    if (has_keyframes != has_video_tags) {
      return "Python MiniMax-H3 FL2VA requires image-aware prompt_embed with "
             "keyframes and text-only prompt_embed without keyframes";
    }
  }
  return nullptr;
}

const char* validate_minimax_h3_fl2va_request(const DiTRequestParams& params) {
  if (params.request_kind != DiTRequestKind::kVideo) {
    return "Python MiniMax-H3 supports FL2VA with one video per request";
  }
  if (const char* error =
          validate_python_minimax_h3_generation(params.generation_params)) {
    return error;
  }
  if (const char* error = minimax_h3_media_reject_reason(
          params.input_params.media_sources, /*is_ref2va=*/false)) {
    return error;
  }
  return validate_minimax_h3_prompt_embed(params, /*ref2va=*/false);
}

const char* validate_minimax_h3_ref2va_request(const DiTRequestParams& params) {
  if (params.request_kind != DiTRequestKind::kVideo) {
    return "Python MiniMax-H3 supports Ref2VA with one video per request";
  }
  if (const char* error =
          validate_python_minimax_h3_generation(params.generation_params)) {
    return error;
  }
  if (const char* error = minimax_h3_media_reject_reason(
          params.input_params.media_sources, /*is_ref2va=*/true)) {
    return error;
  }
  for (const MediaNamedTensor& source :
       params.input_params.media_sources.entries()) {
    if (source.modality != "image" && source.modality != "video") {
      continue;
    }
    // Before batching, decoders supply images as [C,H,W] and videos as
    // [T,C,H,W].
    const torch::Tensor& tensor = source.tensor;
    const int64_t expected_dims = source.modality == "image" ? 3 : 4;
    if (!tensor.defined() || tensor.dim() != expected_dims) {
      return "Python MiniMax-H3 Ref2VA requires CHW images and TCHW videos";
    }
    const int64_t height = tensor.size(-2);
    const int64_t width = tensor.size(-1);
    if (height <= 0 || width <= 0) {
      return "Python MiniMax-H3 Ref2VA reference images and videos must have "
             "positive dimensions";
    }
    const double aspect_ratio = static_cast<double>(width) / height;
    if (aspect_ratio < 0.25 || aspect_ratio > 4.0) {
      return "Python MiniMax-H3 Ref2VA reference images and videos must have "
             "an aspect ratio between 1:4 and 4:1";
    }
    if (source.modality == "video") {
      const double* fps = xllm::get_tensor_parameter<double>(
          source.parameters, "prompt_video_fps");
      if (fps == nullptr || !std::isfinite(*fps) || *fps <= 0.0) {
        return "Python MiniMax-H3 Ref2VA requires finite positive reference "
               "video fps";
      }
    }
  }
  return validate_minimax_h3_prompt_embed(params, /*ref2va=*/true);
}

const char* validate_minimax_h3_request(const DiTRequestParams& params) {
  return DiTConfig::get_instance().dit_h3_task_type() == "ref2va"
             ? validate_minimax_h3_ref2va_request(params)
             : validate_minimax_h3_fl2va_request(params);
}

const char* validate_flux_inputs(const DiTRequestParams& params, bool fill) {
  const auto& generation = params.generation_params;
  if (params.request_kind != DiTRequestKind::kImage ||
      generation.num_images_per_prompt != 1) {
    return "Python FLUX.1 generates one image per request";
  }
  // The scheduler allocates the full sequence before denoising starts.
  if (generation.num_inference_steps > 1000) {
    return "Python FLUX.1 supports at most 1000 inference steps";
  }
  if (generation.max_sequence_length <= 0 ||
      generation.max_sequence_length > kFluxMaxSequenceLength) {
    return "Python FLUX.1 requires max_sequence_length in [1, 512]";
  }
  if (generation.height % kFluxLatentUnit != 0 ||
      generation.width % kFluxLatentUnit != 0 ||
      !std::isfinite(generation.guidance_scale)) {
    return "Python FLUX.1 requires 16-aligned dimensions and finite "
           "guidance_scale";
  }
  if (generation.true_cfg_scale != 1.0f ||
      !params.input_params.negative_prompt.empty() ||
      !params.input_params.negative_prompt_2.empty()) {
    return "Python FLUX.1 does not support true CFG or negative prompts";
  }
  const auto& sources = params.input_params.tensor_sources;
  if (sources.contains("prompt_embed") !=
      sources.contains("pooled_prompt_embed")) {
    return "Python FLUX.1 takes prompt_embed and pooled_prompt_embed together";
  }
  for (const NamedTensor& source : sources.entries()) {
    const torch::Tensor& tensor = source.tensor;
    if (source.name == "prompt_embed") {
      if (tensor.dim() != 2 || tensor.size(0) == 0 ||
          tensor.size(0) > kFluxMaxSequenceLength ||
          tensor.size(1) != kFluxTextWidth || !tensor.is_floating_point()) {
        return "Python FLUX.1 prompt_embed must be floating point [L, 4096] "
               "with L in [1, 512]";
      }
    } else if (source.name == "pooled_prompt_embed") {
      if (tensor.dim() != 1 || tensor.size(0) != kFluxPooledWidth ||
          !tensor.is_floating_point()) {
        return "Python FLUX.1 pooled_prompt_embed must be floating point [768]";
      }
    } else if (source.name == "latent" ||
               (fill && source.name == "masked_image_latent")) {
      // Fill packs the masked image and all 16x16 mask pixels per token.
      const bool masked = source.name == "masked_image_latent";
      const int64_t width = 4 * kFluxLatentChannels +
                            (masked ? kFluxLatentUnit * kFluxLatentUnit : 0);
      if (tensor.dim() != 2 ||
          tensor.size(0) != (generation.height / kFluxLatentUnit) *
                                (generation.width / kFluxLatentUnit) ||
          tensor.size(1) != width || !tensor.is_floating_point()) {
        return masked
                   ? "Python FLUX.1 masked_image_latent must be floating point "
                     "[height/16 * width/16, 320]"
                   : "Python FLUX.1 latent must be floating point [height/16 * "
                     "width/16, 64]";
      }
    } else {
      return "Unsupported tensor source for Python FLUX.1";
    }
  }
  return nullptr;
}

const char* validate_flux_request(const DiTRequestParams& params) {
  if (params.input_params.media_sources.size() != 0) {
    return "Python FLUX.1 requires text-to-image input";
  }
  return validate_flux_inputs(params, /*fill=*/false);
}

const char* validate_flux_fill_request(const DiTRequestParams& params) {
  const auto& media = params.input_params.media_sources;
  if (media.size() != 2 || !media.contains("image") ||
      !media.contains("mask_image") || media.at(0).modality != "image" ||
      media.at(1).modality != "image") {
    return "Python FLUX.1 Fill requires one image and one mask_image";
  }
  return validate_flux_inputs(params, /*fill=*/true);
}

const char* validate_flux_control_request(const DiTRequestParams& params) {
  const auto& media = params.input_params.media_sources;
  if (media.size() != 1 || media.at(0).modality != "image") {
    return "Python FLUX.1 Control requires one control image";
  }
  return validate_flux_inputs(params, /*fill=*/false);
}

const std::unordered_map<std::string, DiTModelPolicy>& policy_table() {
  static const std::unordered_map<std::string, DiTModelPolicy> table = {
      {"Flux2Pipeline",
       {.validate = validate_flux2,
        .validate_request =
            validate_flux2_request</*RequiresPromptEmbed=*/true>}},
      {"Flux2KleinPipeline",
       {.validate = validate_flux2,
        .validate_request =
            validate_flux2_request</*RequiresPromptEmbed=*/false>}},
      {"WanImageToVideoPipeline",
       {.cache_dit = true,
        .online_quantization = true,
        .sparse_attention = true,
        .sp_communication_overlap = true,
        .dual_transformer = true,
        .wan_vae = true,
        .validate = validate_wan_i2v,
        .validate_request = validate_wan_i2v_request}},
      {"QwenImageEditPipeline",
       {.image_vae_options = true,
        .validate = validate_qwen_image_edit,
        .validate_request =
            validate_qwen_image_edit_request</*AllowMultipleImages=*/false>}},
      {"QwenImageEditPlusPipeline",
       {.image_vae_options = true,
        .validate = validate_qwen_image_edit,
        .validate_request =
            validate_qwen_image_edit_request</*AllowMultipleImages=*/true>}},
      {"FluxPipeline",
       {.cache_dit = true,
        .image_cache_blocks = flux_cache_blocks,
        .validate = validate_flux,
        .validate_request = validate_flux_request}},
      {"FluxFillPipeline",
       {.cache_dit = true,
        .image_cache_blocks = flux_cache_blocks,
        .validate = validate_flux,
        .validate_request = validate_flux_fill_request}},
      {"Flux3DistilledModularPipeline",
       {.validate = validate_flux3,
        .validate_request = validate_flux3_request}},
      {"FluxControlPipeline",
       {.cache_dit = true,
        .image_cache_blocks = flux_cache_blocks,
        .validate = validate_flux,
        .validate_request = validate_flux_control_request}},
      {"MiniMaxH3ImagePipeline",
       {.sp_communication_overlap = true,
        .minimax_h3_image = true,
        .validate = validate_minimax_h3_image,
        .validate_request = validate_minimax_h3_image_request}},
      {"MiniMaxH3ModularPipeline",
       {.cache_dit = true,
        .online_quantization = true,
        .sp_communication_overlap = true,
        .minimax_h3 = true,
        .validate = validate_minimax_h3,
        .validate_request = validate_minimax_h3_request}},
  };
  return table;
}

// Only build the diagnostic on rejection. Feature support may still depend
// on the checkpoint components and worker topology.
std::string supported_pipelines(bool DiTModelPolicy::* feature = nullptr) {
  std::vector<std::string> names;
  names.reserve(policy_table().size());
  for (const auto& [name, policy] : policy_table()) {
    if (feature == nullptr || policy.*feature) {
      names.emplace_back(name);
    }
  }
  std::sort(names.begin(), names.end());
  return absl::StrJoin(names, ", ");
}

}  // namespace

DiTTensorSources prepare_encoder_input(DiTInputParams& inputs,
                                       const std::string& request_id,
                                       int32_t encoder_root_rank,
                                       bool broadcast) {
  DiTTensorSources encoder = std::exchange(inputs.encoder_inputs, {});
  for (auto& source : encoder.entries()) {
    if (source.name != "input_ids") {
      continue;
    }
    source.parameters["request_id"] = request_id;
    auto metadata = source.parameters;
    metadata["encoder_root_rank"] = static_cast<int64_t>(encoder_root_rank);
    metadata["broadcast"] = broadcast;
    inputs.tensor_sources.add("conditioning",
                              torch::tensor({encoder_root_rank}, torch::kLong),
                              std::move(metadata));
    break;
  }
  return encoder;
}

const DiTModelPolicy* find_dit_model_policy(const std::string& model_type) {
  const auto& table = policy_table();
  const auto it = table.find(model_type);
  return it == table.end() ? nullptr : &it->second;
}

void validate_dit_vae_decode_dtype(const DiTModelPolicy* policy,
                                   const std::string& dtype,
                                   bool is_npu) {
  if (dtype == "bf16") {
    CHECK(policy != nullptr && policy->wan_vae)
        << "dit_vae_decode_dtype=bf16 requires Python Wan I2V";
  } else if (dtype == "fp16") {
    CHECK(is_npu && policy != nullptr && policy->minimax_h3)
        << "dit_vae_decode_dtype=fp16 requires Python MiniMax-H3 on Ascend NPU";
  }
}

namespace {

void validate_pipeline_options(const DiTModelPolicy* policy,
                               const DiTConfig& config,
                               bool python_npu) {
  validate_dit_vae_decode_dtype(
      policy, config.dit_vae_decode_dtype(), python_npu);
  if (config.w8a8_dynamic_enabled()) {
    CHECK(python_npu && policy != nullptr && policy->online_quantization)
        << "dit_online_quantization=w8a8_dynamic requires a Python pipeline "
           "that implements it on Ascend NPU: "
        << supported_pipelines(&DiTModelPolicy::online_quantization);
  }
  if (config.dit_minimax_h3_rainfusion_enabled()) {
    CHECK(python_npu && policy != nullptr && policy->minimax_h3)
        << "RainFusion requires Python MiniMax-H3 on Ascend NPU";
  }
  if (config.enable_cache_dit()) {
    CHECK(policy != nullptr && policy->cache_dit)
        << "Cache-DiT requires a Python pipeline that implements it: "
        << supported_pipelines(&DiTModelPolicy::cache_dit);
  }
  if (config.dit_minimax_h3_vae_decoder_partition()) {
    CHECK(policy != nullptr && policy->minimax_h3)
        << "dit_minimax_h3_vae_decoder_partition requires Python MiniMax-H3";
  }
}

}  // namespace

const DiTModelPolicy& resolve_dit_model_policy(const DiTModelContext& context) {
  const bool python_impl =
      xllm::ModelConfig::is_python_model_impl(context.model_impl);
  const DiTModelPolicy* policy =
      python_impl ? find_dit_model_policy(context.model_type) : nullptr;
  const bool python_npu =
      python_impl && xllm::Platform::is_npu() &&
      context.tensor_options.device().type() == xllm::Platform::type_torch();
  validate_pipeline_options(policy, DiTConfig::get_instance(), python_npu);
  CHECK(policy != nullptr && python_npu)
      << "Unsupported DiT pipeline " << context.model_type
      << " for model_impl=" << context.model_impl << " on "
      << context.tensor_options.device();
  policy->validate(context);
  return *policy;
}

std::string resolve_dit_model_type(const std::string& checkpoint_model_type,
                                   const std::string& model_id) {
  return find_dit_model_policy(checkpoint_model_type) != nullptr
             ? checkpoint_model_type
             : model_id;
}

xllm::Status validate_dit_checkpoint(const std::filesystem::path& root,
                                     const std::string& model_id) {
  const auto index = read_dit_model_index(root);
  if (!index.hasValue()) {
    return index.error();
  }
  if (find_dit_model_policy(
          resolve_dit_model_type(index->model_type, model_id))) {
    return {};
  }
  return {xllm::StatusCode::INVALID_ARGUMENT,
          "Unsupported diffusion pipeline '" + index->model_type + "' in " +
              root.string() +
              ". Registered pipelines: " + supported_pipelines()};
}

const char* DiTRequestPolicy::validate(const DiTRequestParams& params) const {
  const auto& generation = params.generation_params;
  if (params.request_kind == DiTRequestKind::kImage &&
      generation.enable_cache_dit) {
    if (image_cache_blocks_ == 0) {
      return "Image Cache-DiT requires a supported service with "
             "--enable_cache_dit=true";
    }
    const auto& cache = generation.cache_dit_params;
    if (static_cast<int64_t>(cache.fn_compute_blocks) +
            cache.bn_compute_blocks >
        image_cache_blocks_) {
      return "Cache-DiT Fn + Bn exceeds the transformer block count";
    }
  }
  return validator ? validator(params) : nullptr;
}

DiTRequestPolicy resolve_dit_request_policy(const xllm::Options& options) {
  const DiTModelPolicy* policy = nullptr;
  if (xllm::ModelConfig::is_python_model_impl(options.model_impl())) {
    const auto index = read_dit_model_index(options.model_path());
    CHECK(index.hasValue()) << index.error().message();
    policy = find_dit_model_policy(
        resolve_dit_model_type(index->model_type, options.model_id()));
  }
  const auto& config = DiTConfig::get_instance();
  validate_pipeline_options(policy, config, xllm::Platform::is_npu());
  if (policy == nullptr) {
    return {};
  }
  // Every Python DiT pipeline serves one request at a time.
  DiTRequestPolicy request{.validator = policy->validate_request,
                           .required_batch_size = 1};
  if (policy->wan_vae && config.vae_size() > 1) {
    request.validator = [validate = policy->validate_request,
                         vae_size = config.vae_size()](
                            const DiTRequestParams& params) -> const char* {
      if (const char* error = validate(params)) {
        return error;
      }
      const int32_t latent_height =
          params.generation_params.height / kWanSpatialCompressionRatio;
      if (latent_height < vae_size) {
        return "Python Wan I2V requires at least one latent row per VAE rank";
      }
      return nullptr;
    };
  }
  if (config.enable_cache_dit() && policy->image_cache_blocks) {
    request.image_cache_blocks_ = policy->image_cache_blocks(options);
  }
  if (policy->minimax_h3_image) {
    auto& defaults = request.image_defaults;
    defaults.width = 2048;
    defaults.height = 2048;
    defaults.num_inference_steps = 6;
    defaults.guidance_scale = 1.0f;
    defaults.max_sequence_length = 4096;
  }
  if (policy->minimax_h3) {
    const std::string& task = config.dit_h3_task_type();
    request.encoder_tp = minimax_h3_encoder_tp(options);
    request.video_request_policy = VideoRequestPolicy{
        .module = "xllm_omni.python.dit.video_request",
        .task = task,
        .fps = 24,
        .validate = minimax_h3_generation_reject_reason,
        .validate_references =
            task == "ref2va" ? minimax_h3_reference_reject_reason : nullptr};
  }
  return request;
}

}  // namespace xllm_omni
