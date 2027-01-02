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
#include <cstdint>

#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/core/framework/config/execution_config.h"

namespace xllm_omni::policies {
namespace {

class MiniMaxH3ImagePolicy final : public DiTModelPolicy {
 private:
  void configure_pipeline(const DiTModelContext& context,
                          DiTPipelineOptions& options) const override {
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
    CHECK(!DiTKernelConfig::get_instance().dit_sparse_attention_enabled())
        << "MiniMax-H3-Image requires dense attention";
    CHECK(context.loader.get_quant_args("transformer").quant_method().empty())
        << "MiniMax-H3-Image requires floating point weights";

    options.sp_exchange_async = async_exchange_group(parallel.sp.get());
    options.encoder_tp = parallel.world.get();
    options.tp_collectives = parallel.tp.get();
  }

  DiTRequestPolicy make_request_policy(
      const xllm::Options& /*options*/) const override {
    DiTRequestPolicy request(validate_request);
    auto& defaults = request.image_defaults;
    defaults.width = 2048;
    defaults.height = 2048;
    defaults.num_inference_steps = 6;
    defaults.guidance_scale = 1.0f;
    defaults.max_sequence_length = 4096;
    return request;
  }

  static const char* validate_request(const DiTRequestParams& params) {
    const auto& input = params.input_params;
    const auto& generation = params.generation_params;
    if (params.request_kind != DiTRequestKind::kImage ||
        generation.num_images_per_prompt != 1) {
      return "MiniMax-H3-Image generates one image per request";
    }
    if (generation.num_inference_steps != 6 ||
        generation.guidance_scale != 1.0f ||
        generation.true_cfg_scale != 1.0f) {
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
        return "MiniMax-H3-Image output exceeds output_shm_size, increase it "
               "or "
               "disable SHM";
      }
    }
    if (input.tensor_sources.size() != 0 || !input.prompt_2.empty() ||
        !input.negative_prompt.empty() || !input.negative_prompt_2.empty()) {
      return "MiniMax-H3-Image accepts a single positive prompt and optional "
             "reference images";
    }
    if (input.media_sources.contains("mask_image")) {
      return "MiniMax-H3-Image does not support masks";
    }
    if (input.media_sources.size() > 16) {
      return "MiniMax-H3-Image supports at most 16 reference images";
    }
    for (const auto& source : input.media_sources.entries()) {
      const auto& image = source.tensor;
      if (source.modality != "image" || image.dim() != 3 ||
          image.size(0) != 3 || image.scalar_type() != torch::kUInt8) {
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
};

}  // namespace

void register_minimax_h3_image(Registry& registry) {
  static const MiniMaxH3ImagePolicy image;
  registry.emplace("MiniMaxH3ImagePipeline", &image);
}

}  // namespace xllm_omni::policies
