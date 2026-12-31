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

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm-omni/core/framework/parallel_state/minimax_h3_ref2va_topology.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/core/common/options.h"
#include "xllm/core/platform/platform.h"
#include "xllm/core/util/json_reader.h"
#include "xllm/core/util/tensor_helper.h"

namespace xllm_omni::policies {
namespace {

class MiniMaxH3Policy final : public DiTModelPolicy {
 private:
  CacheDiTMode cache_dit_mode() const override {
    return CacheDiTMode::ON_DEMAND;
  }

  bool supports_option(PipelineOption option) const override {
    return option == PipelineOption::W8A8_DYNAMIC ||
           option == PipelineOption::VAE_DECODE_FP16 ||
           option == PipelineOption::RAINFUSION ||
           option == PipelineOption::VAE_DECODER_PARTITION;
  }

  void configure_pipeline(const DiTModelContext& context,
                          DiTPipelineOptions& options) const override {
    const auto& model_config = DiTModelConfig::get_instance();
    const auto& minimax_h3_config = model_config.minimax_h3_config;
    const auto& kernel_config = DiTKernelConfig::get_instance();
    const DiTParallelArgs& parallel = context.parallel;
    const std::string& task_type = minimax_h3_config.task_type();
    const bool ref2va = model_config.is_minimax_h3_ref2va();
    CHECK(!ref2va || !kernel_config.dit_laser_attention_enabled())
        << "Python MiniMax-H3 Ref2VA requires "
           "dit_laser_attention_enabled=false";
    CHECK(!kernel_config.dit_sparse_attention_enabled())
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
            ref2va_target, parallel, minimax_h3_config)) {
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

    options.sp_exchange_async = async_exchange_group(parallel.sp.get());
    options.kwargs["video_vae_fp16"] =
        DiTVaeConfig::get_instance().dit_vae_decode_dtype() == "fp16";
    options.kwargs["rainfusion_enabled"] =
        minimax_h3_config.enable_rainfusion();
    options.kwargs["rainfusion_wide"] = minimax_h3_config.rainfusion_wide();
    options.kwargs["task_type"] = task_type;
    options.tp_broadcast = parallel.tp.get();
    options.tp_collectives = parallel.tp.get();
    const auto& video_config = DiTVideoConfig::get_instance();
    if (video_config.uses_shared_encoder()) {
      configure_shared_encoder(video_config, parallel, options);
    }
    if (ref2va && minimax_h3_config.vae_decoder_partition()) {
      const int32_t tp_rank = parallel.tp ? parallel.tp->rank() : 0;
      CHECK_EQ(tp_rank, parallel.vae->rank() % 2)
          << "MiniMax-H3 video VAE decoder partition requires each TP2 pair to "
             "own adjacent VAE ranks";
      options.kwargs["vae_decoder_partition"] = true;
      options.vae_barrier = parallel.vae.get();
    }
  }

  static void configure_shared_encoder(const DiTVideoConfig& video_config,
                                       const DiTParallelArgs& parallel,
                                       DiTPipelineOptions& options) {
    options.kwargs["conditioning_cache_mib"] =
        video_config.dit_video_conditioning_cache_mib();
    options.kwargs["encoder_rank"] = parallel.rank;
    options.kwargs["encoder_offload"] =
        video_config.dit_video_encoder_offload();
    options.encoder_broadcast = parallel.world.get();
    const int32_t size = video_config.encoder_group_size(
        parallel.world_size, parallel.sizes.text_encoder_tp);
    const std::string& mode = video_config.dit_video_encoder_parallel();
    if ((mode == "tp" || mode == "auto") && parallel.rank >= size) {
      return;
    }
    xllm::ProcessGroup* group = size == parallel.world_size
                                    ? parallel.world.get()
                                    : parallel.text_encoder_tp.get();
    CHECK_EQ(group ? group->world_size() : 1, size);
    options.encoder_tp = group;
  }

  DiTRequestPolicy make_request_policy(
      const xllm::Options& options) const override {
    DiTRequestPolicy request(validate_request);
    const auto& model_config = DiTModelConfig::get_instance();
    request.encoder_tp = encoder_tp(options);
    request.video_request_policy = VideoRequestPolicy{
        .module = "xllm_omni.python.dit.video_request",
        .task = model_config.minimax_h3_config.task_type(),
        .fps = 24,
        .validate = minimax_h3_generation_reject_reason,
        .validate_references = model_config.is_minimax_h3_ref2va()
                                   ? minimax_h3_reference_reject_reason
                                   : nullptr};
    return request;
  }

  static std::optional<int32_t> encoder_tp(const xllm::Options& options) {
    const auto& video_config = DiTVideoConfig::get_instance();
    if (!video_config.uses_shared_encoder() ||
        video_config.dit_video_encoder_parallel() != "auto") {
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

  static const char* validate_request(const DiTRequestParams& params) {
    const bool ref2va = DiTModelConfig::get_instance().is_minimax_h3_ref2va();
    if (params.request_kind != DiTRequestKind::kVideo) {
      return ref2va ? "Python MiniMax-H3 supports Ref2VA with one video per "
                      "request"
                    : "Python MiniMax-H3 supports FL2VA with one video per "
                      "request";
    }
    const auto& generation = params.generation_params;
    if (generation.audio_sampling_rate != 32000) {
      return "Python MiniMax-H3 requires 32 kHz audio";
    }
    // The model policy also applies when the served model ID is an alias.
    if (const char* error = minimax_h3_generation_reject_reason(generation)) {
      return error;
    }
    const auto& media = params.input_params.media_sources;
    if (const char* error = minimax_h3_media_reject_reason(media, ref2va)) {
      return error;
    }
    if (ref2va) {
      if (const char* error = validate_references(media)) {
        return error;
      }
    }
    return validate_prompt_embed(params, ref2va);
  }

  static const char* validate_references(const DiTMediaSources& media) {
    for (const MediaNamedTensor& source : media.entries()) {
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
    return nullptr;
  }

  static const char* validate_prompt_embed(const DiTRequestParams& params,
                                           bool ref2va) {
    const bool shared = params.input_params.encoder_inputs.size() > 0;
    const auto source =
        shared
            ? params.input_params.encoder_inputs.get_named_tensor("input_ids")
            : params.input_params.tensor_sources.get_named_tensor(
                  "prompt_embed");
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
      return "Python MiniMax-H3 requires a floating point [L, 5120] "
             "prompt_embed";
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
};

}  // namespace

void register_minimax_h3(Registry& registry) {
  static const MiniMaxH3Policy video;
  registry.emplace("MiniMaxH3ModularPipeline", &video);
}

}  // namespace xllm_omni::policies
