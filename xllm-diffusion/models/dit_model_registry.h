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

#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "core/framework/model_loader/model_args_loader.h"
#include "xllm-diffusion/model/dit_model.h"
#include "xllm-diffusion/model_context/dit_model_context.h"

namespace xllm {

using DiTModelFactory =
    std::function<std::unique_ptr<DiTModel>(const DiTModelContext&)>;
using DiTModelArgsLoader =
    std::function<bool(const JsonReader&, DiTModelArgs*)>;

class DiTModelRegistry final {
 public:
  static void register_model_factory(const std::string& name,
                                     DiTModelFactory factory);
  static DiTModelFactory get_model_factory(const std::string& name);
  static bool has_model_factory(const std::string& name);
  static void register_model_args_loader(const std::string& name,
                                         DiTModelArgsLoader loader);
  static DiTModelArgsLoader get_model_args_loader(const std::string& name);
};

std::unique_ptr<DiTModel> create_dit_model(const DiTModelContext& context);

template <typename Pipeline>
class DiTModelRegistrar final {
 public:
  explicit DiTModelRegistrar(const std::string& name) {
    DiTModelRegistry::register_model_factory(
        name, [](const DiTModelContext& context) {
          Pipeline model(context);
          model->eval();
          return std::make_unique<DiTModelImpl<Pipeline>>(
              std::move(model), context.get_tensor_options());
        });
  }
};

#define REGISTER_DIT_MODEL_WITH_VARNAME(VarName, ModelType, ModelClass) \
  const DiTModelRegistrar<ModelClass> VarName##_registered { #ModelType }

#define REGISTER_DIT_MODEL(ModelType, ModelClass) \
  REGISTER_DIT_MODEL_WITH_VARNAME(ModelType, ModelType, ModelClass)

#define REGISTER_DIT_MODEL_ARGS(ModelType, ...)                      \
  const bool ModelType##_args_loader_registered = []() {             \
    DiTModelRegistry::register_model_args_loader(                    \
        #ModelType, [](const JsonReader& json, DiTModelArgs* args) { \
          UNUSED_PARAMETER(json);                                    \
          UNUSED_PARAMETER(args);                                    \
          __VA_ARGS__();                                             \
          return true;                                               \
        });                                                          \
    return true;                                                     \
  }()

}  // namespace xllm
