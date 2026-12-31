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

#include "models/model_registry.h"

namespace xllm::qwen3_5_mtp {

inline bool load_model_args(const JsonReader& json,
                            ModelArgs* args,
                            const std::string& base_type,
                            const std::string& mtp_type) {
  ModelArgsLoader base_loader = ModelRegistry::get_model_args_loader(base_type);
  if (base_loader == nullptr || base_loader(json, args) == false) {
    return false;
  }

  int32_t mtp_num_layers = args->num_nextn_predict_layers();
  if (mtp_num_layers <= 0) {
    mtp_num_layers = 1;
  }
  args->model_type(mtp_type);
  args->num_nextn_predict_layers(mtp_num_layers);
  args->n_layers(mtp_num_layers);
  args->layer_types(std::vector<std::string>(
      static_cast<size_t>(mtp_num_layers), "full_attention"));
  return true;
}

REGISTER_MODEL_ARGS_LOADER(qwen3_5_mtp,
                           [](const JsonReader& json, ModelArgs* args) {
                             return load_model_args(
                                 json, args, "qwen3_5_text", "qwen3_5_mtp");
                           });

REGISTER_MODEL_ARGS_LOADER(qwen3_5_moe_mtp,
                           [](const JsonReader& json, ModelArgs* args) {
                             return load_model_args(json,
                                                    args,
                                                    "qwen3_5_moe_text",
                                                    "qwen3_5_moe_mtp");
                           });

}  // namespace xllm::qwen3_5_mtp
