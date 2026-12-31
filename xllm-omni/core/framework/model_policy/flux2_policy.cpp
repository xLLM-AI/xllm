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

#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"

namespace xllm_omni::policies {
namespace {

constexpr int32_t kFluxMaxSequenceLength = 512;

template <bool RequiresPromptEmbed>
class Flux2Policy final : public DiTModelPolicy {
 private:
  void configure_pipeline(const DiTModelContext& context,
                          DiTPipelineOptions& /*options*/) const override {
    require_eager_single_request("Python FLUX.2");
    const DiTModelConfig& config = DiTModelConfig::get_instance();
    const DiTParallelArgs& parallel = context.parallel;
    CHECK(!config.kernel.dit_laser_attention_enabled() &&
          !config.kernel.dit_sparse_attention_enabled())
        << "Python FLUX.2 requires dense attention";
    CHECK(parallel.world_size == parallel.sizes.tp && parallel.sizes.vae == 1 &&
          parallel.sizes.text_encoder_tp == 1 &&
          (parallel.sizes.tp == 1 || parallel.tp.get() != nullptr))
        << "Python FLUX.2 supports tensor parallelism only";
    CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
        << "Python FLUX.2 requires dense floating point weights";
  }

  DiTRequestPolicy make_request_policy(
      const xllm::Options& /*options*/) const override {
    return DiTRequestPolicy(validate_request);
  }

  static const char* validate_request(const DiTRequestParams& params) {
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
          latent.size(0) != 128 ||
          latent.size(1) != generation.height / kPatch ||
          latent.size(2) != generation.width / kPatch) {
        return "Python FLUX.2 latent must be floating point [128, height/16, "
               "width/16]";
      }
    }
    return nullptr;
  }
};

}  // namespace

void register_flux2(Registry& registry) {
  static const Flux2Policy</*RequiresPromptEmbed=*/true> flux2;
  static const Flux2Policy</*RequiresPromptEmbed=*/false> klein;
  registry.emplace("Flux2Pipeline", &flux2);
  registry.emplace("Flux2KleinPipeline", &klein);
}

}  // namespace xllm_omni::policies
