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

#pragma once

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "models/model_registry.h"
#include "processors/minimax_m3_processor.h"
#include "processors/multimodal_processor_pipeline.h"

namespace xllm {

REGISTER_MODEL_BACKEND(minimax_m3_vl, "llm");
REGISTER_MODEL_BACKEND(minimax_m3_dspark, /*Backend=*/"llm");

using MiniMaxM3Processor = MultimodalProcessor<MiniMaxM3PromptProcessor,
                                               MiniMaxM3ImageProcessor,
                                               MiniMaxM3VideoProcessor>;
REGISTER_MULTIMODAL_PROCESSOR(minimax_m3_vl, MiniMaxM3Processor);

REGISTER_MODEL_ARGS_LOADER(
    minimax_m3_vl,
    [](const JsonReader& json, ModelArgs* args) {
      const auto* text_config = json.resolve("text_config");
      if (text_config == nullptr || !text_config->is_object()) {
        LOG(ERROR) << "MiniMax-M3 requires a text_config object.";
        return false;
      }

      LOAD_ARG_OR(image_token_id, "image_token_index", 200025);
      LOAD_ARG_OR(video_token_id, "video_token_index", 200026);
      LOAD_ARG_OR(vision_start_token_id, "vision_start_token_id", 200029);
      LOAD_ARG_OR(vision_end_token_id, "vision_end_token_id", 200030);
      LOAD_ARG_OR(
          mm_temporal_patch_size,
          "vision_config.img_token_compression_config.temporal_patch_size",
          2);
      LOAD_ARG_OR(
          mm_image_merge_size,
          "vision_config.img_token_compression_config.spatial_merge_size",
          2);
      LOAD_ARG_OR(dtype, "torch_dtype", "bfloat16");
      LOAD_ARG(dtype, "text_config.dtype");
      LOAD_ARG(hidden_size, "text_config.hidden_size");
      LOAD_ARG(vocab_size, "text_config.vocab_size");
      LOAD_ARG(n_layers, "text_config.num_hidden_layers");
      LOAD_ARG(n_heads, "text_config.num_attention_heads");
      LOAD_ARG(n_kv_heads, "text_config.num_key_value_heads");
      LOAD_ARG(head_dim, "text_config.head_dim");
      LOAD_ARG(max_position_embeddings, "text_config.max_position_embeddings");
      LOAD_ARG(rms_norm_eps, "text_config.rms_norm_eps");
      LOAD_ARG(rope_theta, "text_config.rope_theta");
      LOAD_ARG(rotary_dim, "text_config.rotary_dim");
      LOAD_ARG(use_qk_norm, "text_config.use_qk_norm");
      LOAD_ARG(attention_bias, "text_config.attention_bias");
      LOAD_ARG(tie_word_embeddings, "text_config.tie_word_embeddings");

      LOAD_ARG_OR(bos_token_id, "text_config.bos_token_id", 200019);
      LOAD_ARG_OR(eos_token_id, "text_config.eos_token_id", 200020);
      LOAD_ARG_OR(pad_token_id, "text_config.pad_token_id", 200000);
      SET_ARG(stop_token_ids,
              std::unordered_set<int32_t>{args->eos_token_id()});

      LOAD_ARG(hidden_act, "text_config.hidden_act");
      LOAD_ARG(swiglu_limit, "text_config.swiglu_limit");

      // The target and draft checkpoints both declare minimax_m3_vl.
      const auto architectures =
          json.value<std::vector<std::string>>("architectures");
      if (architectures &&
          std::ranges::find(*architectures,
                            /*value=*/"DSparkMiniMaxDraftModel") !=
              architectures->end()) {
        SET_ARG(model_type, "minimax_m3_dspark");
        LOAD_ARG(intermediate_size, "text_config.dspark_ffn_hidden_size");
        LOAD_ARG(markov_rank, "text_config.dspark_markov_rank");
        if (args->n_layers() <= 0 || args->intermediate_size() <= 0 ||
            args->markov_rank() <= 0) {
          LOG(ERROR) << "MiniMax-M3 DSpark requires a positive layer count, "
                        "FFN hidden size and Markov rank.";
          return false;
        }
        LOAD_SLIDING_WINDOW();
        // Use one paged window for all layers. The generic layer type
        // parser does not accept the checkpoint's sliding_attention label.
        const auto layer_types =
            json.value<std::vector<std::string>>("text_config.layer_types");
        if (args->sliding_window() <= 0 || !layer_types ||
            static_cast<int64_t>(layer_types->size()) != args->n_layers() ||
            !std::ranges::all_of(*layer_types, [](const std::string& type) {
              return type == "sliding_attention";
            })) {
          LOG(ERROR) << "MiniMax-M3 DSpark requires sliding attention in "
                        "every draft layer and a positive sliding window.";
          return false;
        }
        args->attention_args().causal(
            json.value_or<bool>({"text_config.is_causal",
                                 "is_causal",
                                 "text_config.dflash_config.causal",
                                 "dflash_config.causal",
                                 "causal"},
                                /*default_value=*/true));
        SET_ARG(first_k_dense_replace, static_cast<int32_t>(args->n_layers()));
        SET_ARG(num_experts, 0);
        return true;
      }

      SET_ARG(model_type, "minimax_m3_vl");
      LOAD_ARG(intermediate_size, "text_config.dense_intermediate_size");
      LOAD_ARG(moe_intermediate_size, "text_config.intermediate_size");
      LOAD_ARG(n_routed_experts, "text_config.num_local_experts");
      SET_ARG(num_experts, args->n_routed_experts());
      LOAD_ARG(n_shared_experts, "text_config.n_shared_experts");
      LOAD_ARG(shared_expert_intermediate_size,
               "text_config.shared_intermediate_size");
      LOAD_ARG(num_experts_per_tok, "text_config.num_experts_per_tok");
      LOAD_ARG(scoring_func, "text_config.scoring_func");
      LOAD_ARG(routed_scaling_factor, "text_config.routed_scaling_factor");
      SET_ARG(norm_topk_prob, true);

      const auto moe_layers =
          json.value<std::vector<int32_t>>("text_config.moe_layer_freq");
      if (moe_layers.has_value()) {
        const auto first_moe =
            std::find(moe_layers->begin(), moe_layers->end(), 1);
        SET_ARG(first_k_dense_replace,
                static_cast<int32_t>(first_moe - moe_layers->begin()));
      }

      LOAD_ARG(indexer_enabled_layers,
               "text_config.sparse_attention_config.sparse_attention_freq");
      const auto& enabled = args->indexer_enabled_layers();
      if (!json.value_or<bool>(
              "text_config.sparse_attention_config.use_sparse_attention",
              false) ||
          static_cast<int64_t>(enabled.size()) != args->n_layers() ||
          std::any_of(enabled.begin(), enabled.end(), [](int32_t value) {
            return value != 0 && value != 1;
          })) {
        LOG(ERROR) << "MiniMax-M3 requires a binary sparse attention map with "
                      "one entry per layer.";
        return false;
      }
      // The indexer has several query heads and one shared cached key head.
      LOAD_ARG(index_n_heads,
               "text_config.sparse_attention_config.sparse_num_index_heads");
      LOAD_ARG(index_head_dim,
               "text_config.sparse_attention_config.sparse_index_dim");
      LOAD_ARG(index_topk,
               "text_config.sparse_attention_config.sparse_topk_blocks");
      return true;
    });

}  // namespace xllm
