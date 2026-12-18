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

#include "models/dit/dit_model_policy.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/common/options.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/request/dit_request_params.h"
#include "core/util/json_reader.h"
#include "core/util/tensor_helper.h"
#include "models/model_registry.h"

namespace xllm {
namespace {
std::optional<int32_t> minimax_h3_encoder_tp(const Options& options) {
  const auto& config = DiTConfig::get_instance();
  if (config.dit_video_encoder_device() != "shared" ||
      config.dit_video_encoder_parallel() != "auto") {
    return std::nullopt;
  }
  JsonReader reader;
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
          tensor.size(2) != generation.height / 8 ||
          tensor.size(3) != generation.width / 8 ||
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
  const auto* tags = get_tensor_parameter<std::vector<int64_t>>(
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
      const double* fps =
          get_tensor_parameter<double>(source.parameters, "prompt_video_fps");
      if (fps == nullptr || !std::isfinite(*fps) || *fps <= 0.0) {
        return "Python MiniMax-H3 Ref2VA requires finite positive reference "
               "video fps";
      }
    }
  }
  return validate_minimax_h3_prompt_embed(params, /*ref2va=*/true);
}

}  // namespace

DiTTensorSources prepare_dit_encoder_input(DiTInputParams& inputs,
                                           const std::string& request_id,
                                           int32_t root,
                                           bool broadcast) {
  DiTTensorSources encoder = std::exchange(inputs.encoder_inputs, {});
  for (auto& source : encoder.entries()) {
    if (source.name != "input_ids") {
      continue;
    }
    source.parameters["request_id"] = request_id;
    auto metadata = source.parameters;
    metadata["encoder_root"] = static_cast<int64_t>(root);
    metadata["broadcast"] = broadcast;
    inputs.tensor_sources.add("conditioning",
                              torch::tensor({root}, torch::kLong),
                              std::move(metadata));
    break;
  }
  return encoder;
}

std::string resolve_dit_model_type(const std::string& checkpoint_model_type,
                                   const std::string& model_id) {
  return ModelRegistry::get_model_backend(checkpoint_model_type) == "dit"
             ? checkpoint_model_type
             : model_id;
}

DiTRequestPolicy resolve_dit_request_policy(const Options& options,
                                            const std::string& model_impl) {
  if (!ModelConfig::is_python_model_impl(model_impl)) {
    return {};
  }
  const std::string model_type = resolve_dit_model_type(
      get_model_type(options.model_path(), options.backend()),
      options.model_id());
  if (model_type == "MiniMaxH3ModularPipeline") {
    const std::string& task = DiTConfig::get_instance().dit_h3_task_type();
    return {
        .encoder_tp = minimax_h3_encoder_tp(options),
        .validator = task == "ref2va" ? validate_minimax_h3_ref2va_request
                                      : validate_minimax_h3_fl2va_request,
        .required_batch_size = 1,
        .video_prompt = VideoPromptPolicy{
            "xllm.python.dit.video_request",
            task,
            24,
            minimax_h3_generation_reject_reason,
            task == "ref2va" ? minimax_h3_reference_reject_reason : nullptr}};
  }
  if (model_type == "WanImageToVideoPipeline") {
    return {.validator = validate_wan_i2v_request, .required_batch_size = 1};
  }
  return {};
}

}  // namespace xllm
