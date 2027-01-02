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
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"

namespace xllm_omni::policies {
namespace {

template <bool AllowMultipleImages>
class QwenImageEditPolicy final : public DiTModelPolicy {
 private:
  void configure_pipeline(const DiTModelContext& context,
                          DiTPipelineOptions& options) const override {
    require_eager_single_request("Python Qwen Image Edit");
    const auto& kernel_config = DiTKernelConfig::get_instance();
    const DiTParallelArgs& parallel = context.parallel;
    CHECK(!kernel_config.dit_sparse_attention_enabled() &&
          !kernel_config.dit_laser_attention_enabled())
        << "Python Qwen Image Edit requires dense attention";
    CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
        << "Python Qwen Image Edit requires floating point weights";
    CHECK(parallel.sizes.cfg == 1 && parallel.sizes.dp == 1 &&
          parallel.sizes.text_encoder_tp == 1 && parallel.sizes.vae == 1)
        << "Python Qwen Image Edit requires CFG1, DP1, text encoder TP1 and "
           "VAE1";
    CHECK((parallel.sizes.tp == 1 || parallel.tp.get() != nullptr) &&
          (parallel.sizes.sp == 1 || parallel.sp.get() != nullptr))
        << "Python Qwen Image Edit requires the configured TP and SP groups";

    const auto& vae = DiTVaeConfig::get_instance();
    options.kwargs["vae_image_size"] = vae.dit_vae_image_size();
    options.kwargs["vae_tiling"] = vae.dit_enable_vae_tiling();
  }

  DiTRequestPolicy make_request_policy(
      const xllm::Options& /*options*/) const override {
    return DiTRequestPolicy(validate_request);
  }

  static const char* validate_request(const DiTRequestParams& params) {
    const auto& media = params.input_params.media_sources;
    if (params.request_kind != DiTRequestKind::kImage ||
        (AllowMultipleImages ? media.size() == 0 : media.size() != 1)) {
      return AllowMultipleImages
                 ? "Python Qwen Image Edit Plus requires one or more input "
                   "images"
                 : "Python Qwen Image Edit requires exactly one input image";
    }
    if (media.contains("mask_image")) {
      return "Python Qwen Image Edit does not support masks";
    }
    for (const auto& source : media.entries()) {
      const auto& image = source.tensor;
      if (source.modality != "image" || image.dim() != 3 ||
          image.size(0) != 3 || image.scalar_type() != torch::kUInt8) {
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
        if (tensor.dim() != 2 || tensor.size(0) == 0 ||
            tensor.size(1) != 3584 || !tensor.is_floating_point()) {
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
};

}  // namespace

void register_qwen_image_edit(Registry& registry) {
  static const QwenImageEditPolicy</*AllowMultipleImages=*/false> edit;
  static const QwenImageEditPolicy</*AllowMultipleImages=*/true> plus;
  registry.emplace("QwenImageEditPipeline", &edit);
  registry.emplace("QwenImageEditPlusPipeline", &plus);
}

}  // namespace xllm_omni::policies
