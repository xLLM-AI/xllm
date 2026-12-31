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

#include <cmath>
#include <cstdint>

#include "xllm-omni/core/framework/config/cache_dit_options.h"
#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/core/common/options.h"
#include "xllm/core/util/json_reader.h"

namespace xllm_omni::policies {
namespace {

constexpr int64_t kFluxLatentChannels = 16;
// An 8x VAE downsample times diffusers' 2x2 patch.
constexpr int64_t kFluxLatentUnit = 16;
constexpr int64_t kFluxTextWidth = 4096;
constexpr int64_t kFluxPooledWidth = 768;
constexpr int32_t kFluxMaxSequenceLength = 512;

enum class FluxTask : int8_t { TEXT_TO_IMAGE, FILL, CONTROL };

template <FluxTask Task>
class FluxPolicy final : public DiTModelPolicy {
 private:
  CacheDiTMode cache_dit_mode() const override {
    // Always install the cache reduction callback. Only enabled services
    // import Cache-DiT during pipeline construction.
    return CacheDiTOptions::get_instance().enable_cache_dit()
               ? CacheDiTMode::PRELOAD
               : CacheDiTMode::ON_DEMAND;
  }

  void configure_pipeline(const DiTModelContext& context,
                          DiTPipelineOptions& /*options*/) const override {
    const auto& kernel_config = DiTKernelConfig::get_instance();
    CHECK(!kernel_config.dit_laser_attention_enabled())
        << "Python FLUX.1 requires dit_laser_attention_enabled=false";
    CHECK(!kernel_config.dit_sparse_attention_enabled())
        << "Python FLUX.1 requires dense attention";
    require_eager_single_request("Python FLUX.1");
    CHECK_EQ(context.parallel.world_size, 1)
        << "Python FLUX.1 requires one rank";
    CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
        << "Python FLUX.1 requires dense floating point weights";
  }

  DiTRequestPolicy make_request_policy(
      const xllm::Options& options) const override {
    if (!CacheDiTOptions::get_instance().enable_cache_dit()) {
      return DiTRequestPolicy(validate_request);
    }
    xllm::JsonReader reader;
    CHECK(reader.parse(options.model_path() + "/transformer/config.json"));
    const int32_t joint = reader.value_or<int32_t>("num_layers", 19);
    const int32_t single = reader.value_or<int32_t>("num_single_layers", 38);
    CHECK_GE(joint, 0);
    CHECK_GE(single, 0);
    return DiTRequestPolicy(validate_request,
                            static_cast<int64_t>(joint) + single);
  }

  static const char* validate_request(const DiTRequestParams& params) {
    const auto& media = params.input_params.media_sources;
    if constexpr (Task == FluxTask::FILL) {
      if (media.size() != 2 || !media.contains("image") ||
          !media.contains("mask_image") || media.at(0).modality != "image" ||
          media.at(1).modality != "image") {
        return "Python FLUX.1 Fill requires one image and one mask_image";
      }
    } else if constexpr (Task == FluxTask::CONTROL) {
      if (media.size() != 1 || media.at(0).modality != "image") {
        return "Python FLUX.1 Control requires one control image";
      }
    } else if (media.size() != 0) {
      return "Python FLUX.1 requires text-to-image input";
    }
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
      return "Python FLUX.1 takes prompt_embed and pooled_prompt_embed "
             "together";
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
          return "Python FLUX.1 pooled_prompt_embed must be floating point "
                 "[768]";
        }
      } else if (source.name == "latent" ||
                 (Task == FluxTask::FILL &&
                  source.name == "masked_image_latent")) {
        // Fill packs the masked image and all 16x16 mask pixels per token.
        const bool masked = source.name == "masked_image_latent";
        const int64_t width = 4 * kFluxLatentChannels +
                              (masked ? kFluxLatentUnit * kFluxLatentUnit : 0);
        if (tensor.dim() != 2 ||
            tensor.size(0) != (generation.height / kFluxLatentUnit) *
                                  (generation.width / kFluxLatentUnit) ||
            tensor.size(1) != width || !tensor.is_floating_point()) {
          return masked ? "Python FLUX.1 masked_image_latent must be floating "
                          "point "
                          "[height/16 * width/16, 320]"
                        : "Python FLUX.1 latent must be floating point "
                          "[height/16 * "
                          "width/16, 64]";
        }
      } else {
        return "Unsupported tensor source for Python FLUX.1";
      }
    }
    return nullptr;
  }
};

}  // namespace

void register_flux(Registry& registry) {
  static const FluxPolicy<FluxTask::TEXT_TO_IMAGE> text;
  static const FluxPolicy<FluxTask::FILL> fill;
  static const FluxPolicy<FluxTask::CONTROL> control;
  registry.emplace("FluxPipeline", &text);
  registry.emplace("FluxFillPipeline", &fill);
  registry.emplace("FluxControlPipeline", &control);
}

}  // namespace xllm_omni::policies
