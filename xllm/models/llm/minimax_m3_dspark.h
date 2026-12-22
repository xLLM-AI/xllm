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
#include <vector>

#include "models/llm/minimax_m3.h"
#include "models/model_registry.h"

namespace xllm {

REGISTER_MODEL_BACKEND(minimax_m3_dspark, /*Backend=*/"llm");

REGISTER_MODEL_ARGS_LOADER(
    minimax_m3_dspark,
    [](const JsonReader& json, ModelArgs* args) {
      if (!load_minimax_m3_text_args(json, args)) {
        return false;
      }

      SET_ARG(model_type, "minimax_m3_dspark");
      LOAD_ARG(intermediate_size, "text_config.dspark_ffn_hidden_size");
      LOAD_ARG(markov_rank, "text_config.dspark_markov_rank");
      if (args->intermediate_size() <= 0 || args->markov_rank() <= 0) {
        LOG(ERROR) << "MiniMax-M3 DSpark requires a positive FFN hidden size "
                      "and Markov rank.";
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
                              /*default_value=*/false));
      SET_ARG(first_k_dense_replace, static_cast<int32_t>(args->n_layers()));
      SET_ARG(num_experts, 0);
      return true;
    });

}  // namespace xllm
