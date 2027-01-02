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

#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/config/dit_parallel_config.h"
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"

namespace xllm_omni::policies {
namespace {

constexpr int32_t kWanSpatialCompressionRatio = 8;

class WanI2VPolicy final : public DiTModelPolicy {
 private:
  CacheDiTMode cache_dit_mode() const override {
    return CacheDiTMode::ON_DEMAND;
  }

  bool supports_option(PipelineOption option) const override {
    return option == PipelineOption::W8A8_DYNAMIC ||
           option == PipelineOption::VAE_DECODE_BF16;
  }

  void configure_pipeline(const DiTModelContext& context,
                          DiTPipelineOptions& options) const override {
    const auto& kernel_config = DiTKernelConfig::get_instance();
    const DiTParallelArgs& parallel = context.parallel;
    require_eager_single_request("Python Wan I2V");
    // A second transformer component is what tells Wan2.2 from Wan2.1.
    const bool dual_transformer = context.loader.has_component("transformer_2");
    if (dual_transformer) {
      CHECK(!kernel_config.dit_sparse_attention_enabled())
          << "Python Wan2.2 I2V requires dense attention";
      CHECK(
          !DiTModelConfig::get_instance().w8a8_dynamic_enabled() &&
          context.loader.get_quant_args("transformer").quant_method().empty() &&
          context.loader.get_quant_args("transformer_2").quant_method().empty())
          << "Python Wan2.2 I2V requires floating point weights for both "
             "experts";
    } else if (kernel_config.dit_sparse_attention_enabled()) {
      CHECK_EQ(kernel_config.dit_sparse_attention_pool_size(), 128)
          << "Python Wan RainFusion requires 128-token blocks";
      CHECK_EQ(kernel_config.dit_sparse_attention_mask_refresh_steps(), 1)
          << "Python Wan RainFusion recomputes the mask on each call";
      options.kwargs["rainfusion"] = DiTPipelineOptions::Dictionary{
          {"version", kernel_config.dit_sparse_attention_version()},
          {"sparsity", kernel_config.dit_sparse_attention_sparsity()},
          {"start_step",
           kernel_config.dit_sparse_attention_sparse_start_step()}};
    }
    CHECK(parallel.sizes.cfg == 1 && parallel.sizes.dp == 1 &&
          parallel.sizes.text_encoder_tp == 1)
        << "Python Wan I2V requires CFG1, DP1 and text encoder TP1";
    CHECK(parallel.sizes.vae == 1 || parallel.vae.get() != nullptr)
        << "Python Wan I2V requires a VAE group when vae_size > 1";

    options.sp_exchange_async = async_exchange_group(parallel.sp.get());
    options.kwargs["vae_decode_dtype"] =
        DiTVaeConfig::get_instance().dit_vae_decode_dtype();
    options.kwargs["dual_transformer"] = dual_transformer;
    options.tp_comm_name = parallel.tp.get();
  }

  DiTRequestPolicy make_request_policy(
      const xllm::Options& /*options*/) const override {
    const int32_t vae_size = DiTParallelConfig::get_instance().vae_size();
    return DiTRequestPolicy([vae_size](const DiTRequestParams& params) {
      return validate_request(params, vae_size);
    });
  }

  static const char* validate_request(const DiTRequestParams& params,
                                      int32_t vae_size) {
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
        !std::isfinite(generation.flow_shift) ||
        generation.flow_shift <= 0.0f) {
      return "Python Wan I2V requires positive 16-aligned dimensions, frames, "
             "steps and flow_shift, finite guidance_scale, and "
             "max_sequence_length=512";
    }
    if (!std::isfinite(generation.guidance_scale_2) ||
        !(generation.boundary_ratio >= 0.0f &&
          generation.boundary_ratio <= 1.0f)) {
      return "Python Wan I2V requires finite guidance_scale_2 and "
             "boundary_ratio "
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
    if (generation.height / kWanSpatialCompressionRatio < vae_size) {
      return "Python Wan I2V requires at least one latent row per VAE rank";
    }
    return nullptr;
  }
};

}  // namespace

void register_wan_i2v(Registry& registry) {
  static const WanI2VPolicy wan;
  registry.emplace("WanImageToVideoPipeline", &wan);
}

}  // namespace xllm_omni::policies
