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

#pragma once

#include "core/framework/multimodal/mposition.h"
#include "models/model_registry.h"
#include "models/qwen2_vl_base.h"
#include "models/vision/qwen2_5_vision.h"
#include "processors/multimodal_processor_pipeline.h"
#include "processors/qwen2_vl_image_processor.h"
#include "processors/qwen2_vl_prompt_processor.h"
#include "processors/qwen2_vl_video_processor.h"

namespace xllm {

class Qwen2_5_VLForConditionalGenerationImpl final
    : public Qwen2VLForConditionalGenerationBase<Qwen2_5_VisionTransformer> {
 public:
  explicit Qwen2_5_VLForConditionalGenerationImpl(const ModelContext& context)
      : Qwen2VLForConditionalGenerationBase(context),
        return_full_embeddings_(context.enable_return_mm_full_embeddings()) {}

  MMDict get_multimodal_embeddings(const ModelParams& input_params) {
    auto embeddings =
        Qwen2VLForConditionalGenerationBase::get_multimodal_embeddings(
            input_params);
    const auto& data = input_params.multimodal->mm_data;
    const auto timestamps = data.get<torch::Tensor>("second_per_grid_ts");
    if (timestamps && timestamps->defined()) {
      encode(data,
             "pixel_values_videos",
             "video_grid_thw",
             "video|embedding",
             embeddings);
    }
    return embeddings;
  }

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) {
    if (return_full_embeddings_) {
      return hidden_states;
    }
    return Qwen2VLForConditionalGenerationBase::pooler(hidden_states,
                                                       selected_idxes);
  }

  void load_model(std::unique_ptr<ModelLoader> loader) {
    load_weights(std::move(loader), {"visual.", "model.visual."});
  }

 private:
  bool return_full_embeddings_;
};
TORCH_MODULE(Qwen2_5_VLForConditionalGeneration);

using Qwen25VLMultimodalProcessor = MultimodalProcessor<Qwen2VLPromptProcessor,
                                                        Qwen2VLImageProcessor,
                                                        Qwen2VLVideoProcessor>;
REGISTER_MULTIMODAL_PROCESSOR(qwen2_5_vl, Qwen25VLMultimodalProcessor);
REGISTER_CAUSAL_MODEL(qwen2_5_vl, Qwen2_5_VLForConditionalGeneration);
REGISTER_MPOSITION_GENERATOR(qwen2_5_vl, QwenVLMPositionGenerator);

REGISTER_MODEL_ARGS(qwen2_5_vl, [&] {
  // Text config
  LOAD_ARG_OR(bos_token_id, "bos_token_id", 151643);
  LOAD_ARG_OR(eos_token_id, "eos_token_id", 151645);
  LOAD_ARG_OR(pad_token_id, "pad_token_id", 151643);
  LOAD_ARG_OR(vision_start_token_id, "vision_start_token_id", 151652);
  LOAD_ARG_OR(vision_end_token_id, "vision_end_token_id", 151653);
  LOAD_ARG_OR(vision_token_id, "vision_token_id", 151654);
  LOAD_ARG_OR(image_token_id, "image_token_id", 151655);
  LOAD_ARG_OR(video_token_id, "video_token_id", 151656);
  LOAD_ARG_OR(hidden_act, "hidden_act", "silu");
  LOAD_ARG_OR(hidden_size, "hidden_size", 3584);
  LOAD_ARG_OR(intermediate_size, "intermediate_size", 18944);
  LOAD_ARG_OR(max_position_embeddings, "max_position_embeddings", 128000);
  LOAD_ARG_OR(max_window_layers, "max_window_layers", 28);
  LOAD_ARG_OR(model_type, "model_type", "qwen2_5_vl");
  LOAD_ARG_OR(attention_bias,
              (std::vector<std::string>{"text_config.attention_bias",
                                        "attention_bias"}),
              true);
  LOAD_ARG_OR(n_heads, "num_attention_heads", 28);
  LOAD_ARG_OR(n_layers, "num_hidden_layers", 28);
  LOAD_ARG_OR(n_kv_heads, "num_key_value_heads", 4);
  LOAD_ARG_OR(rms_norm_eps, "rms_norm_eps", 1e-06);
  LOAD_ARG_OR(rope_theta, "rope_theta", 1000000.0f);
  LOAD_SLIDING_WINDOW(/*default_value=*/32768);
  LOAD_ARG_OR(tie_word_embeddings, "tie_word_embeddings", false);
  LOAD_ARG_OR(dtype, "torch_dtype", "");
  LOAD_ARG_OR_FUNC(head_dim, "head_dim", [&] {
    return args->hidden_size() / args->n_heads();
  });

  // Vision config
  LOAD_ARG_OR(mm_num_hidden_layers, "vision_config.depth", 32);
  LOAD_ARG_OR(mm_hidden_act, "vision_config.hidden_act", "silu");
  LOAD_ARG_OR(mm_hidden_size, "vision_config.hidden_size", 1280);
  LOAD_ARG_OR(mm_intermediate_size, "vision_config.intermediate_size", 3420);
  LOAD_ARG_OR(mm_num_attention_heads, "vision_config.num_heads", 16);
  LOAD_ARG_OR(mm_num_channels, "vision_config.in_chans", 3);
  LOAD_ARG_OR(mm_projection_dim, "vision_config.out_hidden_size", 3584);
  LOAD_ARG_OR(mm_patch_size, "vision_config.patch_size", 14);
  LOAD_ARG_OR(mm_spatial_merge_size, "vision_config.spatial_merge_size", 2);
  LOAD_ARG_OR_FUNC(mm_image_merge_size, "vision_config.image_merge_size", [&] {
    return args->mm_spatial_merge_size();
  });
  LOAD_ARG_OR(mm_spatial_patch_size, "vision_config.spatial_patch_size", 14);
  LOAD_ARG_OR(mm_window_size, "vision_config.window_size", 112);
  LOAD_ARG_OR(mm_fullatt_block_indexes,
              "vision_config.fullatt_block_indexes",
              std::vector<int64_t>({7, 15, 23, 31}));
  LOAD_ARG_OR(mm_tokens_per_second, "vision_config.tokens_per_second", 2);
  LOAD_ARG_OR(mm_temporal_patch_size, "vision_config.temporal_patch_size", 2);
  LOAD_ARG_OR_FUNC(mm_head_dim, "head_dim", [&] {
    return args->mm_hidden_size() / args->mm_num_attention_heads();
  });

  LOAD_ARG_OR(rope_scaling_rope_type, "rope_scaling.type", "mrope");
  LOAD_ARG_OR(rope_scaling_mrope_section,
              "rope_scaling.mrope_section",
              std::vector<int64_t>({16, 24, 24}));
  LOAD_ARG_OR(vocab_size, "vocab_size", 152064);
  if (args->rope_scaling_rope_type() == "default") {
    args->rope_scaling_rope_type() = "mrope";
  }
});

}  // namespace xllm
