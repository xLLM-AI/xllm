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
#include "processors/multimodal_processor_pipeline.h"
#include "processors/qwen2_vl_image_processor.h"
#include "processors/qwen3_vl_prompt_processor.h"
#include "processors/qwen3_vl_video_processor.h"
#if !defined(USE_NPU)
#include "core/framework/model/model_output.h"
#include "core/layers/common/lm_head.h"
#include "models/qwen3.h"
#include "models/qwen3_vl_base.h"
#endif

namespace xllm {

#if !defined(USE_NPU)
using Qwen3_VLForConditionalGenerationImpl =
    Qwen3VLForConditionalGenerationBase<QWen3ForCausalLM>;
TORCH_MODULE(Qwen3_VLForConditionalGeneration);

REGISTER_CAUSAL_MODEL(qwen3_vl, Qwen3_VLForConditionalGeneration);
#endif

using Qwen3VLMultimodalProcessor = MultimodalProcessor<Qwen3VLPromptProcessor,
                                                       Qwen2VLImageProcessor,
                                                       Qwen3VLVideoProcessor>;

REGISTER_MULTIMODAL_PROCESSOR(qwen3_vl, Qwen3VLMultimodalProcessor);
REGISTER_MPOSITION_GENERATOR(qwen3_vl, Qwen3VLMPositionGenerator);

const ModelArgsLoader kQwen3VLModelArgsLoader = [](const JsonReader& json,
                                                   ModelArgs* args) {
  // text config
  // LOAD_ARG_OR(attention_dropout, "attention_dropout", 0.0);
  LOAD_ARG_OR(model_type, "model_type", "qwen3_vl");
  LOAD_ARG_OR(bos_token_id, "text_config.bos_token_id", 151643);
  LOAD_ARG_OR(eos_token_id, "text_config.eos_token_id", 151645);
  LOAD_ARG_OR(
      vision_start_token_id, "text_config.vision_start_token_id", 151652);
  LOAD_ARG_OR(vision_end_token_id, "text_config.vision_end_token_id", 151653);
  LOAD_ARG_OR(vision_token_id, "text_config.vision_token_id", 151654);
  LOAD_ARG_OR(image_token_id, "text_config.image_token_id", 151655);
  LOAD_ARG_OR(video_token_id, "text_config.video_token_id", 151656);
  LOAD_ARG_OR(hidden_act, "text_config.hidden_act", "silu");
  LOAD_ARG_OR(hidden_size, "text_config.hidden_size", 3584);
  LOAD_ARG_OR(intermediate_size, "text_config.intermediate_size", 18944);
  LOAD_ARG_OR(
      max_position_embeddings, "text_config.max_position_embeddings", 128000);
  LOAD_ARG_OR(max_window_layers, "text_config.max_window_layers", 28);
  LOAD_ARG_OR(n_heads, "text_config.num_attention_heads", 32);
  LOAD_ARG_OR(n_layers, "text_config.num_hidden_layers", 48);
  LOAD_ARG_OR(n_kv_heads, "text_config.num_key_value_heads", 4);
  LOAD_ARG_OR(rms_norm_eps, "text_config.rms_norm_eps", 1e-06);
  LOAD_ARG_OR(rope_theta, "text_config.rope_theta", 5000000.0f);
  LOAD_SLIDING_WINDOW(
      /*enabled_default_window=*/32768,
      /*window_keys=*/{"text_config.sliding_window", "sliding_window"});
  LOAD_ARG_OR(tie_word_embeddings, "text_config.tie_word_embeddings", false);
  LOAD_ARG(rope_scaling_mrope_section,
           "text_config.rope_scaling.mrope_section");
  LOAD_ARG_OR(dtype, "text_config.dtype", "bfloat16");
  // LOAD_ARG_OR(transformers_version, "transformers_version", "4.41.2");
  // LOAD_ARG_OR(use_cache, "use_cache", true);
  LOAD_ARG_OR_FUNC(head_dim, "text_config.head_dim", [&] {
    return args->hidden_size() / args->n_heads();
  });
  // vision_config
  LOAD_ARG_OR(mm_num_hidden_layers, "vision_config.depth", 27);
  LOAD_ARG_OR(mm_hidden_act, "vision_config.hidden_act", "gelu_pytorch_tanh");
  LOAD_ARG_OR(mm_hidden_size, "vision_config.hidden_size", 1152);
  LOAD_ARG_OR(mm_intermediate_size, "vision_config.intermediate_size", 4304);
  LOAD_ARG_OR(mm_num_attention_heads, "vision_config.num_heads", 16);
  LOAD_ARG_OR(mm_num_channels, "vision_config.in_channels", 3);
  LOAD_ARG_OR(mm_projection_dim, "vision_config.out_hidden_size", 4096);
  LOAD_ARG_OR(mm_patch_size, "vision_config.patch_size", 16);
  LOAD_ARG_OR(mm_num_position_embeddings,
              "vision_config.num_position_embeddings",
              2304);
  LOAD_ARG_OR(mm_spatial_merge_size, "vision_config.spatial_merge_size", 2);
  LOAD_ARG(mm_deepstack_visual_indexes,
           "vision_config.deepstack_visual_indexes");
  LOAD_ARG_OR(mm_temporal_patch_size, "vision_config.temporal_patch_size", 2);
  // Read the vision-scoped key so the top-level fallback in JsonReader does
  // not resolve "head_dim" against text_config: Qwen3-VL keeps the text
  // head_dim (128) under text_config and derives the vision head_dim from
  // vision_config.hidden_size / vision_config.num_heads (1152 / 16 = 72).
  LOAD_ARG_OR_FUNC(mm_head_dim, "vision_config.head_dim", [&] {
    return args->mm_hidden_size() / args->mm_num_attention_heads();
  });

  LOAD_ARG_OR(
      rope_scaling_rope_type, "vision_config.rope_scaling.type", "mrope");
  LOAD_ARG_OR(vocab_size, "text_config.vocab_size", 151936);
  return true;
};

REGISTER_MODEL_ARGS_LOADER(qwen3_vl, kQwen3VLModelArgsLoader);
REGISTER_MODEL_ARGS_LOADER(Qwen3VLForConditionalGeneration,
                           kQwen3VLModelArgsLoader);
}  // namespace xllm
