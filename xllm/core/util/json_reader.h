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

#pragma once
#include <absl/strings/str_split.h>

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace xllm {

// an thin wrapper around nlohmann/json to read json files.
// it supports read keys with dot notation from json.
// for example: value_or("a.b.c", 0) will return 100 for following json:
// {
//   "a": {
//     "b": {
//       "c": 100
//     }
//   }
// }
//
class JsonReader {
 public:
  // parse the json file, return true if success
  bool parse(const std::string& json_file_path);

  // parse json content from a string, return true if success
  bool parse_text(const std::string& json_text);

  // check if the json contains the key, key can be nested with dot notation
  bool contains(const std::string& key) const;

  template <typename T, typename T2>
  T value_or(const std::vector<std::string>& keys, T2 default_value) const {
    for (const auto& key : keys) {
      if (auto data = value<T>(key)) {
        return std::move_if_noexcept(data.value());
      }
    }
    // may introduce implicit conversion from T2 to T
    return default_value;
  }

  template <typename T, typename T2>
  T value_or(const std::string& key, T2 default_value) const {
    if (auto data = value<T>(key)) {
      return std::move_if_noexcept(data.value());
    }
    // may introduce implicit conversion from T2 to T
    return default_value;
  }

  template <typename T>
  std::optional<T> value(const std::string& key) const {
    if (auto data = resolve(key)) {
      if (data->is_null() || data->is_object()) {
        // cannot convert null or object data to T
        return std::nullopt;
      }
      return data->get<T>();
    }
    return std::nullopt;
  }

  // Some tokenizer configs store multiple named templates in an array.
  // Scalar-only readers must skip those without disabling array-valued keys.
  template <typename T>
  std::optional<T> scalar(const std::string& key) const {
    const auto* data = resolve(key);
    if (data == nullptr || data->is_null() || data->is_structured()) {
      return std::nullopt;
    }
    return data->get<T>();
  }

  // Resolve a dot-separated key path against a json object; returns nullptr if
  // any segment is missing.
  static const nlohmann::json* resolve_path(const nlohmann::json& root,
                                            const std::string& key) {
    const std::vector<std::string> keys = absl::StrSplit(key, '.');
    const nlohmann::json* data = &root;
    for (const auto& k : keys) {
      if (data->contains(k)) {
        data = &(*data)[k];
      } else {
        return nullptr;
      }
    }
    return data;
  }

  // Resolve a dot-separated key path against the top-level document. Loaders
  // that need to read from a "text_config" subtree must spell the path
  // explicitly (e.g. "text_config.num_hidden_layers"); the reader does not
  // perform an implicit fallback that would silently redirect vision-side keys
  // (e.g. "head_dim") to the text subtree.
  const nlohmann::json* resolve(const std::string& key) const {
    return resolve_path(data_, key);
  }

  nlohmann::json data() const { return data_; }

  // Mutable access to the parsed document, for in-place rewrites that avoid a
  // dump()/parse_text() round-trip. The reader keeps no derived state, so
  // resolve()/value() see mutations immediately.
  nlohmann::json& mutable_data() { return data_; }

 private:
  nlohmann::json data_;
};

}  // namespace xllm
