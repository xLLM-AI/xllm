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

#include <type_traits>
#include <utility>

#include "core/common/macros.h"
#include "core/util/json_reader.h"
#include "core/util/type_traits.h"  // IWYU pragma: keep

namespace xllm {

template <typename T>
using ModelArgValue = remove_optional_t<std::remove_cvref_t<T>>;

}  // namespace xllm

#define LOAD_ARG(arg_name, json_name)                                \
  [&] {                                                              \
    using Value = ::xllm::ModelArgValue<decltype(args->arg_name())>; \
    if (auto data_value = json.value<Value>(json_name)) {            \
      args->arg_name() = std::move(*data_value);                     \
    }                                                                \
  }()

#define LOAD_ARG_OR(arg_name, json_name, default_value)                \
  [&] {                                                                \
    using Value = ::xllm::ModelArgValue<decltype(args->arg_name())>;   \
    args->arg_name() = json.value_or<Value>(json_name, default_value); \
  }()

#define LOAD_ARG_OR_FUNC(arg_name, json_name, ...)                   \
  [&] {                                                              \
    using Value = ::xllm::ModelArgValue<decltype(args->arg_name())>; \
    if (auto data_value = json.value<Value>(json_name)) {            \
      args->arg_name() = std::move(*data_value);                     \
    } else {                                                         \
      args->arg_name() = __VA_ARGS__();                              \
    }                                                                \
  }()

#define SET_ARG(arg_name, value) [&] { args->arg_name() = value; }()
