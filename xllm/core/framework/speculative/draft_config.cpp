/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/speculative/draft_config.h"

#include <glog/logging.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/util/json_reader.h"

namespace xllm {
namespace {

void adapt_mtp_args(ModelArgs& args,
                    bool is_python_model,
                    [[maybe_unused]] const ModelArgs* target) {
  const int64_t num_layers = args.n_layers();
  const std::string& model_type = args.model_type();
#if defined(USE_NPU) || defined(USE_MLU)
  if (is_glm5_next_family(model_type)) {
    CHECK(!target || (!is_python_model &&
                      is_glm5_next_target_model_type(target->model_type())))
        << "Incompatible GLM MTP target: " << target->model_type();

#if defined(USE_MLU)
    if (!is_python_model) {
      args.index_share_for_mtp_iteration(/*value=*/false);
    }
#endif
    if (model_type != "glm5_next_mtp") {
      CHECK_EQ(args.num_nextn_predict_layers(), 1)
          << "GLM MTP requires exactly one appended prediction layer.";
      CHECK_GT(args.n_layers(), 0);
      args.mtp_start_layer_idx(args.n_layers());
      args.model_type(/*value=*/"glm5_next_mtp");
      args.n_layers(/*value=*/1);
      args.first_k_dense_replace(/*value=*/0);
      args.layer_types(/*value=*/{"deepseek_sparse_attention"});
      args.full_attn_layers(/*value=*/{0});
      args.mlp_layer_types(/*value=*/{"sparse"});
      if (args.index_share_for_mtp_iteration()) {
        args.index_topk_freq(std::max(args.index_topk_freq(), /*b=*/2));
        args.index_skip_topk_offset(/*value=*/0);
        args.index_topk_pattern(/*value=*/"S");
      }
    }
  }

#if defined(USE_MLU)
  const bool normalize_qwen_draft =
      !is_python_model && (is_qwen3_5_target_model_type(model_type) ||
                           is_qwen3_5_mtp_model_type(model_type));
#else
  const bool normalize_qwen_draft = is_qwen3_5_target_model_type(model_type) &&
                                    args.num_nextn_predict_layers() > 0;
#endif
  if (normalize_qwen_draft) {
    int32_t mtp_layers = args.num_nextn_predict_layers();
#if defined(USE_MLU)
    CHECK(!target || is_qwen3_5_target_model_type(target->model_type()))
        << "Incompatible Qwen MTP target: " << target->model_type();
    mtp_layers = std::max(mtp_layers, /*b=*/1);
    args.num_nextn_predict_layers(mtp_layers);
#endif
    args.n_layers(mtp_layers);
    args.layer_types(std::vector<std::string>(mtp_layers,
                                              /*value=*/"full_attention"));
    args.full_attention_interval(/*value=*/1);
#if defined(USE_NPU)
    const bool is_moe = is_qwen3_5_moe_family(model_type);
    args.model_type(is_moe ? "qwen3_5_moe_mtp" : "qwen3_5_mtp");
#endif
  }
#endif
#if !defined(USE_NPU)
  constexpr std::pair<std::string_view, const char*> kDraftTypes[] = {
      {"deepseek_v3", "deepseek_v3_mtp"},
      {"deepseek_v32", "deepseek_v32_mtp"},
      {"deepseek_v4", "deepseek_v4_mtp"},
      {"glm_moe_dsa", "glm_moe_dsa_mtp"},
      {"mimo", "mimo_mtp"},
      {"qwen3_5", "qwen3_5_mtp"},
      {"qwen3_5_moe", "qwen3_5_moe_mtp"},
      {"qwen3_5_text", "qwen3_5_mtp"},
      {"qwen3_5_moe_text", "qwen3_5_moe_mtp"},
  };
  if (args.num_nextn_predict_layers() != 0) {
    for (const auto& [target_type, draft_type] : kDraftTypes) {
      if (model_type == target_type) {
        args.model_type(draft_type);
        break;
      }
    }
  }
#endif
  const int32_t num_draft_layers = args.num_nextn_predict_layers();
  if (num_draft_layers <= 0) {
    return;
  }
  if (args.n_layers() != num_draft_layers) {
    args.mtp_start_layer_idx(args.n_layers()).n_layers(num_draft_layers);
  }
  if (is_qwen3_5_mtp_model_type(args.model_type()) &&
      (has_linear_attention_layers(args) ||
       args.layer_types().size() != static_cast<size_t>(num_draft_layers))) {
    args.layer_types(
        std::vector<std::string>(num_draft_layers, /*value=*/"full_attention"));
    args.full_attention_interval(/*value=*/1);
  }
  // An appended prediction layer owns its index even when it reuses top-k
  // from a previous step. Keep that step pattern for the decoder.
  if (has_dsa_indexer(args)) {
    args.indexer_types(std::vector<std::string>(num_draft_layers, "full"));
  }
  const auto& index_topk_pattern = args.index_topk_pattern();
  if (num_draft_layers < num_layers &&
      index_topk_pattern.size() == static_cast<size_t>(num_layers)) {
    args.index_topk_pattern(
        index_topk_pattern.substr(/*pos=*/0, num_draft_layers));
  }
  args.first_k_dense_replace(
      std::min(args.first_k_dense_replace(), num_draft_layers));
}

void adapt_dspark_args(ModelArgs& args,
                       [[maybe_unused]] const JsonReader& config) {
#if defined(USE_NPU)
  if (args.model_type() == "deepseek_v41") {
    const int32_t num_draft_layers = args.num_nextn_predict_layers();
    CHECK_GT(num_draft_layers, 0)
        << "DeepSeek-V4.1 DSpark requires at least one draft layer.";
    args.n_routed_experts(
        config.value_or<int32_t>("text_config.dspark_n_routed_experts", 128));
    args.num_experts_per_tok(
        config.value_or<int32_t>("text_config.dspark_num_experts_per_tok", 3));
    args.n_activated_experts(args.num_experts_per_tok());
    args.kv_source_layer_ids({});
    args.index_source_layer_ids({});
    args.candidate_source_layer_id(-1);
    args.engram_layer_ids({});
    args.engram_num_embeddings({});
    args.first_k_dense_replace(0);
    args.n_layers(num_draft_layers);
    args.n_hash_layers(0);
    args.compress_ratios(std::vector<int32_t>(num_draft_layers, 0));
    args.enable_swa_bounded_replay(false);
    args.model_type(/*value=*/"deepseek_v41_dspark");
    return;
  }
#endif
  if (is_deepseek_v4_family(args.model_type())) {
    args.model_type(/*value=*/"deepseek_v4_dspark");
#if defined(USE_NPU)
    const auto draft_layers = config.value_or<std::vector<int32_t>>(
        /*key=*/"dspark_target_layer_ids", std::vector<int32_t>{});
    CHECK(!draft_layers.empty())
        << "DeepSeek-V4 DSpark requires at least one draft layer.";
    args.n_layers(static_cast<int64_t>(draft_layers.size()));
    args.n_hash_layers(/*value=*/0);
    args.compress_ratios(std::vector<int32_t>(args.n_layers(), /*value=*/1));
#endif
  } else if (args.model_type() != "glm5_dspark" &&
             args.model_type() != "minimax_m3_dspark") {
    args.model_type(/*value=*/"DSparkDraftModel");
  }
}

std::vector<int32_t> capture_layers_from_config(const JsonReader& reader) {
  // Legacy xLLM/vLLM draft configs already use 0-based post-layer output
  // indices, which match ModelArgs::layers_to_capture directly.
  std::vector<int32_t> capture_layer_ids =
      reader.value_or<std::vector<int32_t>>(
          std::vector<std::string>{"dspark_target_layer_ids",
                                   "target_layer_ids",
                                   "dflash_config.target_layer_ids",
                                   "text_config.dspark_target_layer_ids"},
          std::vector<int32_t>{});
  if (!capture_layer_ids.empty()) {
    return capture_layer_ids;
  }

  // Speculators-format keys are hidden-state boundary indices (0=embedding
  // output, v=output of layer v-1); shift them to the post-layer contract.
  capture_layer_ids = reader.value_or<std::vector<int32_t>>(
      std::vector<std::string>{"aux_hidden_state_layer_ids",
                               "eagle_aux_hidden_state_layer_ids"},
      std::vector<int32_t>{});
  for (int32_t& boundary_id : capture_layer_ids) {
    CHECK_GE(boundary_id, 1)
        << "Embedding capture (eagle_aux_hidden_state_layer_ids boundary "
           "index 0) is not supported; use a decoder-layer boundary index "
           "in [1, num_layers]";
    --boundary_id;
  }
  return capture_layer_ids;
}

}  // namespace

ModelArgsAdapter build_draft_model_args_adapter(std::string_view algorithm,
                                                std::string_view model_impl,
                                                const ModelArgs* target_args) {
  if (algorithm.empty()) {
    return {};
  }

  return [is_mtp = SpeculativeConfig::is_mtp_algorithm(algorithm),
          is_eagle3 = SpeculativeConfig::is_eagle3_algorithm(algorithm),
          is_dspark = SpeculativeConfig::is_dspark_algorithm(algorithm),
          is_block_diffusion =
              SpeculativeConfig::is_block_diffusion_algorithm(algorithm),
          is_python_model = ModelConfig::is_python_model_impl(model_impl),
          is_dflash2 = SpeculativeConfig::is_dflash2_algorithm(algorithm),
          target_args](ModelArgs& args, const JsonReader& config) {
    if (is_eagle3) {
      args.layers_to_capture(config.value_or<std::vector<int32_t>>(
          std::vector<std::string>{"eagle_aux_hidden_state_layer_ids",
                                   "aux_hidden_state_layer_ids"},
          args.layers_to_capture()));
    }
    const auto* draft_vocab = config.resolve(/*key=*/"draft_vocab_size");
    args.draft_vocab_size(draft_vocab ? draft_vocab->get<int64_t>()
                                      : args.vocab_size());
    if (is_block_diffusion) {
      args.layers_to_capture({});
      args.attention_args().causal(config.value_or<bool>(
          std::vector<std::string>{"dflash_config.causal", "causal"}, false));
    }
    if (is_mtp) {
      adapt_mtp_args(args, is_python_model, target_args);
    } else if (is_dspark) {
      adapt_dspark_args(args, config);
    } else if (is_dflash2) {
      args.model_type(/*value=*/"DFlash2DraftModel");
      CHECK_GT(args.dflash2_conv_group_size(), 0);
      CHECK_EQ(args.hidden_size() % args.dflash2_conv_group_size(), 0);
      CHECK_GT(args.dflash2_conv_kernel_size(), 0);
      CHECK_GT(args.dflash2_selector_rank(), 0);
      CHECK_GT(args.dflash2_selector_top_k(), 0);
      CHECK_LE(args.dflash2_selector_top_k(), args.vocab_size());
      if (config.value_or<std::string>("dflash_config.attention_mode", "") ==
          "mla") {
        args.enable_mla(/*enable_mla=*/true);
        args.rope_args().rope_interleave(
            config.value_or<bool>("rope_interleave", true));
        args.kv_lora_rank(config.value_or<int32_t>("kv_lora_rank", 0));
        args.q_lora_rank(config.value_or<int32_t>("q_lora_rank", 0));
        args.qk_nope_head_dim(config.value_or<int32_t>("qk_nope_head_dim", 0));
        args.qk_rope_head_dim(config.value_or<int32_t>("qk_rope_head_dim", 0));
        args.v_head_dim(config.value_or<int32_t>("v_head_dim", 0));
        args.sliding_window(config.value_or<int32_t>("sliding_window", 0));
      }
    } else if (is_block_diffusion) {
      args.model_type(/*value=*/"DFlashDraftModel");
    }
  };
}

void apply_block_diffusion_target_config(ModelArgs& args,
                                         const std::string& draft_model_path) {
  JsonReader reader;
  const std::string config_path = draft_model_path + "/config.json";
  CHECK(reader.parse(config_path))
      << "Failed to parse block-diffusion draft config: " << config_path;
  const int32_t mask_token_id =
      reader.value_or<int32_t>({"dflash_config.mask_token_id",
                                "mask_token_id",
                                "dspark_noise_token_id",
                                "text_config.dspark_noise_token_id"},
                               /*default=*/-1);
  CHECK_GE(mask_token_id, 0)
      << "Block-diffusion draft config requires mask_token_id, "
         "dflash_config.mask_token_id, or dspark_noise_token_id.";
  CHECK_LT(mask_token_id, args.vocab_size())
      << "Block-diffusion mask_token_id exceeds target vocabulary.";
  args.speculative_args().block_diffusion_mask_token_id(mask_token_id);

  auto capture_layer_ids = capture_layers_from_config(reader);
  CHECK(!capture_layer_ids.empty())
      << "Block-diffusion draft config requires dspark_target_layer_ids, "
         "target_layer_ids, dflash_config.target_layer_ids, or "
         "aux_hidden_state_layer_ids: "
      << config_path;
  args.layers_to_capture(std::move(capture_layer_ids));
}

ModelArgsAdapter build_target_model_args_adapter(
    [[maybe_unused]] std::string_view algorithm,
    const std::optional<std::string>& draft_model_path) {
  if (!draft_model_path || draft_model_path->empty()) {
    return {};
  }
#if defined(USE_NPU)
  if (SpeculativeConfig::is_eagle3_algorithm(algorithm)) {
    return [path = *draft_model_path](ModelArgs& args, const JsonReader&) {
      if (!args.layers_to_capture().empty()) {
        return;
      }
      JsonReader reader;
      std::vector<int32_t> layers;
      if (reader.parse(path + "/config.json")) {
        layers = capture_layers_from_config(reader);
      }
      if (layers.empty()) {
        const int32_t num_layers = static_cast<int32_t>(args.n_layers());
        layers = {1, num_layers / 2 - 1, num_layers - 4};
      }
      args.layers_to_capture(std::move(layers));
    };
  }
#endif
  return {};
}

}  // namespace xllm
