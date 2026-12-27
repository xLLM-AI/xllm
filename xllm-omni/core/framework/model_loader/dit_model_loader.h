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

#include <folly/Expected.h>

#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "xllm/core/common/types.h"
#include "xllm/core/framework/quantization/quant_args.h"
#include "xllm/core/framework/state_dict/state_dict.h"
#include "xllm/core/framework/tokenizer/tokenizer_args.h"

namespace xllm_omni {

struct DiTModelIndex {
  std::string model_type;
  nlohmann::json components;
};

folly::Expected<DiTModelIndex, xllm::Status> read_dit_model_index(
    const std::filesystem::path& root);

class DiTFolderLoader final {
 public:
  DiTFolderLoader(std::string folder_path,
                  std::string component_name,
                  std::string model_type);

  std::vector<std::unique_ptr<xllm::StateDict>>& get_state_dicts();
  const std::string& model_weights_path() const { return model_weights_path_; }
  const std::string& dtype() const { return dtype_; }
  const xllm::TokenizerArgs& tokenizer_args() const { return tokenizer_args_; }
  const xllm::QuantArgs& quant_args() const { return quant_args_; }

 private:
  bool load_args(const std::string& model_weights_path);
  bool load_model_args(const std::string& model_weights_path);
  bool load_tokenizer_args(const std::string& model_weights_path);
  bool load_quant_args(const std::string& model_weights_path);

  std::string model_weights_path_;

  std::string model_type_;

  std::string component_name_;
  std::string dtype_;
  xllm::QuantArgs quant_args_;
  xllm::TokenizerArgs tokenizer_args_;

  // sorted model weights files
  std::vector<std::string> model_weights_files_;
  // models weights tensors
  std::vector<std::unique_ptr<xllm::StateDict>> state_dicts_;
};

class DiTModelLoader final {
 public:
  explicit DiTModelLoader(const std::string& model_root_path);

  std::unique_ptr<DiTFolderLoader> take_component_loader(
      const std::string& component);

  bool has_component(const std::string& component) const {
    return name_to_loader_.contains(component);
  }
  const xllm::QuantArgs& get_quant_args(const std::string& component) const;
  const std::string& get_model_type() const { return model_type_; }
  std::string get_torch_dtype() const;

 private:
  std::string model_type_;
  std::unordered_map<std::string, std::unique_ptr<DiTFolderLoader>>
      name_to_loader_;
};
}  // namespace xllm_omni
