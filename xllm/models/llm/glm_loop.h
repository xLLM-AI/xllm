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

#include <cstdint>
#include <string>
#include <vector>

#include "models/llm/glm5_next.h"

namespace xllm {

REGISTER_MODEL_ARGS(glm_loop, [&] {
  glm5_next_args::load_model_args(json, args);
  const int32_t prelude =
      json.value_or<int32_t>("text_config.loop_prelude_layers", -1);
  const int32_t loop = json.value_or<int32_t>("text_config.loop_layers", -1);
  const int32_t cycles = json.value_or<int32_t>("text_config.loop_cycles", -1);
  const int32_t coda =
      json.value_or<int32_t>("text_config.loop_coda_layers", -1);
  CHECK_GE(prelude, 0);
  CHECK_GT(loop, 0);
  CHECK_GE(cycles, 2);
  CHECK_GE(coda, 0);
  CHECK_EQ(args->n_layers(), prelude + loop + coda);
  auto indexer_types = args->indexer_types();
  CHECK_EQ(indexer_types.size(), static_cast<size_t>(args->n_layers()));
  const int32_t extra = loop * (cycles - 1);
  indexer_types.insert(indexer_types.begin() + prelude + loop, extra, "shared");
  SET_ARG(indexer_types, indexer_types);
  SET_ARG(n_layers, args->n_layers() + extra);
  SET_ARG(layer_types,
          std::vector<std::string>(args->n_layers(), "full_attention"));
  SET_ARG(num_nextn_predict_layers, 0);
  SET_ARG(request_level_draft_kv_lengths, true);
  // Fused preparation can produce invalid lengths before indexer replay.
  SET_ARG(force_torch_first_draft, true);
});

REGISTER_MODEL_ARGS(glm_loop_mtp, [&] {
  glm5_next_args::load_model_args(json, args);
  CHECK_EQ(args->n_layers(), 1);
  CHECK_EQ(args->num_nextn_predict_layers(), 1);
  // The exported draft config disables generic DSA sharing. Loop keeps the
  // first draft's selection across iterations, including short contexts.
  SET_ARG(index_share_for_mtp_iteration, true);
  SET_ARG(combined_draft_target_type, "glm_loop");
});

REGISTER_MODEL_BACKEND(glm_loop, "llm");
REGISTER_MODEL_BACKEND(glm_loop_mtp, "llm");

}  // namespace xllm
