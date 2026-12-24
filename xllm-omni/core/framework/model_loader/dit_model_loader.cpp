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

#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"

#include <glog/logging.h>

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <filesystem>
#include <fstream>
#include <utility>
#include <vector>

#include "xllm/core/framework/tokenizer/tokenizer_args.h"
#include "xllm/core/util/json_reader.h"

namespace xllm_omni {

DiTFolderLoader::DiTFolderLoader(std::string folder_path,
                                 std::string component_name,
                                 std::string model_type)
    : model_weights_path_(std::move(folder_path)),
      model_type_(std::move(model_type)),
      component_name_(std::move(component_name)) {
  CHECK(load_args(model_weights_path_))
      << "Failed to load model args from " << model_weights_path_;
  // try to load safetensors first
  for (const auto& entry :
       std::filesystem::directory_iterator(model_weights_path_)) {
    // load bin or safe tensors
    if (entry.path().extension() == ".safetensors") {
      model_weights_files_.push_back(entry.path().string());
    }
  }
  if (!model_weights_files_.empty()) {
    // sort the model weights files by name
    std::sort(model_weights_files_.begin(), model_weights_files_.end());
  }
}

std::vector<std::unique_ptr<xllm::StateDict>>&
DiTFolderLoader::get_state_dicts() {
  if (state_dicts_.empty()) {
    // load state dict
    state_dicts_.reserve(model_weights_files_.size());
    for (auto& model_weights_file : model_weights_files_) {
      LOG(INFO) << "Loading model weights from " << model_weights_file;
      state_dicts_.emplace_back(
          xllm::StateDictFromSafeTensor::load(model_weights_file));
    }
  }
  return state_dicts_;
}

bool DiTFolderLoader::load_args(const std::string& model_weights_path) {
  if (!load_model_args(model_weights_path)) {
    LOG(ERROR) << "Failed to load model args from " << model_weights_path;
    return false;
  }

  if (!load_tokenizer_args(model_weights_path)) {
    LOG(ERROR) << "Failed to load tokenizer args from " << model_weights_path;
    return false;
  }

  if (!load_quant_args(model_weights_path)) {
    LOG(WARNING) << "Failed to load quant args from " << model_weights_path;
    // Non-fatal: not all models have quantization configs.
  }

  return true;
}

bool DiTFolderLoader::load_model_args(const std::string& model_weights_path) {
  bool has_safetensors = false;
  std::filesystem::path model_dir(model_weights_path);

  if (std::filesystem::is_directory(model_dir)) {
    for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
      if (entry.path().extension() == ".safetensors") {
        has_safetensors = true;
        break;
      }
    }
  } else {
    LOG(ERROR) << "Model path is not a valid directory: " << model_weights_path;
    return false;
  }

  auto load_json_config = [&](const std::string& json_filename) -> bool {
    xllm::JsonReader reader;
    std::string json_path = model_weights_path + "/" + json_filename;

    if (!std::filesystem::exists(json_path)) {
      LOG(WARNING) << "JSON config file not found: " << json_path;
      return false;
    }

    if (!reader.parse(json_path)) {
      LOG(ERROR) << "Failed to parse JSON config: " << json_path;
      return false;
    }

    // Python owns each component's configuration. Only the transformer
    // determines the device dtype (Wan's VAE and CLIP may use FP32).
    if (component_name_ == "transformer" ||
        component_name_ == "transformer_2") {
      dtype_ = reader.value_or<std::string>("dtype", "bfloat16");
    }
    return true;
  };

  if (has_safetensors) {
    if (!load_json_config("config.json")) {
      LOG(ERROR) << "Failed to load required config.json for safetensors model";
      return false;
    }
  } else {
    std::filesystem::path tokenizer_config_path =
        model_dir / "tokenizer_config.json";
    if (std::filesystem::exists(tokenizer_config_path)) {
      return true;
    }
    std::vector<std::filesystem::path> json_file_paths;
    for (const auto& entry :
         std::filesystem::directory_iterator(model_weights_path)) {
      if (entry.is_regular_file() &&
          entry.path().extension().string() == ".json") {
        json_file_paths.push_back(entry.path());
      }
    }

    if (json_file_paths.empty()) {
      LOG(ERROR) << "No JSON config files found in " << model_weights_path;
      return false;
    }

    bool loaded_any = false;
    for (const auto& json_file : json_file_paths) {
      if (!load_json_config(json_file.filename().string())) {
        LOG(ERROR) << "Failed to parse JSON file: " << json_file;
        continue;
      }
      loaded_any = true;
    }

    if (!loaded_any) {
      LOG(ERROR) << "No valid JSON config files found in "
                 << model_weights_path;
      return false;
    }
  }

  return true;
}

bool DiTFolderLoader::load_tokenizer_args(
    const std::string& model_weights_path) {
  xllm::JsonReader tokenizer_reader;
  if (!tokenizer_reader.parse(model_weights_path + "/tokenizer_config.json")) {
    return true;
  }

  bool prefer_sentencepiece = false;
  if (auto v = tokenizer_reader.value<std::string>("tokenizer_class")) {
    const std::string& cls = v.value();
    if (cls == "T5Tokenizer" || cls == "T5TokenizerFast" ||
        cls.find("T5") != std::string::npos) {
      prefer_sentencepiece = true;
    }
  }

  // Check tokenizer.json; but prefer SentencePiece when tokenizer_class is
  // T5Tokenizer (e.g. UMT5), because the fast tokenizer produces different
  // token IDs from the SentencePiece tokenizer used during training.
  std::string tokenizer_json_path = model_weights_path + "/tokenizer.json";
  // Qwen Image Edit ships its fast tokenizer with the multimodal processor.
  if (model_type_ == "Qwen2Tokenizer" &&
      !std::filesystem::exists(tokenizer_json_path)) {
    tokenizer_json_path =
        (std::filesystem::path(model_weights_path).parent_path() / "processor" /
         "tokenizer.json")
            .string();
  }
  if (std::filesystem::exists(tokenizer_json_path) && !prefer_sentencepiece) {
    tokenizer_args_.tokenizer_type() = "fast";
    tokenizer_args_.vocab_file() = tokenizer_json_path;
  } else if (std::filesystem::exists(model_weights_path + "/spiece.model")) {
    tokenizer_args_.tokenizer_type() = "sentencepiece";
    tokenizer_args_.vocab_file() = "spiece.model";
  } else if (std::filesystem::exists(model_weights_path + "/tokenizer.model")) {
    tokenizer_args_.tokenizer_type() = "sentencepiece";
    tokenizer_args_.vocab_file() = "tokenizer.model";
  } else {
    LOG(ERROR) << "No tokenizer files found in directory: "
               << model_weights_path;
    return false;
  }

  if (auto v = tokenizer_reader.value<bool>("add_bos_token")) {
    tokenizer_args_.add_bos_token() = v.value();
  }
  if (auto v = tokenizer_reader.value<bool>("add_eos_token")) {
    tokenizer_args_.add_eos_token() = v.value();
  }
  if (auto v = tokenizer_reader.value<std::string>("tokenizer_class")) {
    tokenizer_args_.tokenizer_class() = v.value();
  }
  // read bos_token
  if (auto v = tokenizer_reader.value<std::string>("bos_token.content")) {
    tokenizer_args_.bos_token() = v.value();
  } else if (auto v = tokenizer_reader.value<std::string>("bos_token")) {
    tokenizer_args_.bos_token() = v.value();
  }
  // read eos_token
  if (auto v = tokenizer_reader.value<std::string>("eos_token.content")) {
    tokenizer_args_.eos_token() = v.value();
  } else if (auto v = tokenizer_reader.value<std::string>("eos_token")) {
    tokenizer_args_.eos_token() = v.value();
  }
  // read pad_token
  if (auto v = tokenizer_reader.value<std::string>("pad_token.content")) {
    tokenizer_args_.pad_token() = v.value();
  } else if (auto v = tokenizer_reader.value<std::string>("pad_token")) {
    tokenizer_args_.pad_token() = v.value();
  }

  return true;
}

bool DiTFolderLoader::load_quant_args(const std::string& model_weights_path) {
  // Search for a quant description JSON file by fuzzy name match
  // (e.g. "quant_model_description.json", "quant_desc.json", etc.).
  std::string quant_desc_file_path;
  for (const auto& entry :
       std::filesystem::directory_iterator(model_weights_path)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const auto& path = entry.path();
    if (path.extension() == ".json") {
      std::string stem = path.stem().string();
      boost::algorithm::to_lower(stem);
      if (stem.find("quant") != std::string::npos) {
        quant_desc_file_path = path.string();
        break;
      }
    }
  }
  if (quant_desc_file_path.empty()) {
    return true;  // No quant config — not an error.
  }

  xllm::JsonReader quant_desc_reader;
  if (!quant_desc_reader.parse(quant_desc_file_path)) {
    LOG(WARNING) << "Failed to parse quant description file: "
                 << quant_desc_file_path;
    return true;
  }

  const auto quant_desc_data = quant_desc_reader.data();
  if (!quant_desc_data.is_object()) {
    LOG(WARNING) << "Quant description file is not a JSON object: "
                 << quant_desc_file_path;
    return true;
  }

  std::unordered_map<std::string, std::string> quant_descs;
  bool desc_has_w8a8 = false;
  bool desc_has_w4a8 = false;

  for (auto it = quant_desc_data.begin(); it != quant_desc_data.end(); ++it) {
    if (!it.value().is_string()) {
      continue;
    }
    // Keep only tensor-like keys (contain '.') — skip metadata fields.
    if (it.key().find('.') == std::string::npos) {
      continue;
    }
    const std::string quant_type = it.value().get<std::string>();
    std::string quant_type_lower = quant_type;
    boost::algorithm::to_lower(quant_type_lower);
    if (boost::algorithm::starts_with(quant_type_lower, "w4a8")) {
      desc_has_w4a8 = true;
    } else if (boost::algorithm::starts_with(quant_type_lower, "w8a8")) {
      desc_has_w8a8 = true;
    }
    quant_descs.emplace(it.key(), quant_type);
    // Map "weight_packed" keys to "weight" for compatibility.
    const std::string packed_weight = "weight_packed";
    std::string mapped_key = it.key();
    if (const auto pos = mapped_key.find(packed_weight);
        pos != std::string::npos) {
      mapped_key.replace(pos, packed_weight.size(), "weight");
      quant_descs.emplace(std::move(mapped_key), quant_type);
    }
  }

  quant_args_.quant_descs() = std::move(quant_descs);
  if (desc_has_w4a8) {
    quant_args_.quant_method() = xllm::kQuantMethodAscendInt4;
  } else if (desc_has_w8a8) {
    quant_args_.quant_method() = xllm::kQuantMethodAscendInt8;
  }

  // Read model-level quant metadata.
  if (auto v = quant_desc_reader.value<std::string>("model_quant_type")) {
    auto quantize_type = v.value();
    boost::algorithm::to_lower(quantize_type);
    quant_args_.quantize_type() = quantize_type;
  }
  if (auto v = quant_desc_reader.value<int64_t>("group_size")) {
    quant_args_.group_size() = v.value();
  }
  if (auto v = quant_desc_reader.value<std::string>("version")) {
    quant_args_.quant_version() = v.value();
  }

  LOG(INFO) << "Loaded quant_model_description from " << quant_desc_file_path
            << ", quant_desc_count=" << quant_args_.quant_descs().size()
            << ", quant_method="
            << (quant_args_.quant_method().empty()
                    ? "<empty>"
                    : quant_args_.quant_method());
  return true;
}

folly::Expected<DiTModelIndex, xllm::Status> read_dit_model_index(
    const std::filesystem::path& root) {
  auto path = root / "model_index.json";
  if (!std::filesystem::exists(path)) {
    path = root / "modular_model_index.json";
    if (!std::filesystem::exists(path)) {
      return folly::makeUnexpected(
          xllm::Status(xllm::StatusCode::NOT_FOUND,
                       "No pipeline index in " + root.string()));
    }
  }

  std::ifstream file(path);
  auto index =
      nlohmann::json::parse(file, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (!index.is_object() ||
      (index.contains("_class_name") && !index.at("_class_name").is_string())) {
    return folly::makeUnexpected(
        xllm::Status(xllm::StatusCode::INVALID_ARGUMENT,
                     "Invalid pipeline index " + path.string()));
  }
  std::string model_type = index.value("_class_name", "");
  // H3-Image publishes native and Diffusers weights side by side. Keep the
  // public pipeline name and load the components from the Diffusers index.
  if (model_type == "MiniMaxH3ImagePipeline") {
    const auto modular_path = root / "modular_model_index.json";
    std::ifstream modular_file(modular_path);
    if (!modular_file) {
      return folly::makeUnexpected(
          xllm::Status(xllm::StatusCode::NOT_FOUND,
                       "Missing pipeline index " + modular_path.string()));
    }
    index = nlohmann::json::parse(
        modular_file, /*cb=*/nullptr, /*allow_exceptions=*/false);
    const auto pipeline = index.find("_class_name");
    if (pipeline == index.end() ||
        *pipeline != "MiniMaxH3ImageModularPipeline") {
      return folly::makeUnexpected(xllm::Status(
          xllm::StatusCode::INVALID_ARGUMENT,
          "Invalid MiniMax-H3-Image index " + modular_path.string()));
    }
    index.erase("sample_sigmas");
  }
  return DiTModelIndex{.model_type = std::move(model_type),
                       .components = std::move(index)};
}

DiTModelLoader::DiTModelLoader(const std::string& model_root_path) {
  const std::filesystem::path root(model_root_path);
  auto index = read_dit_model_index(root);
  CHECK(index.hasValue()) << index.error().message();
  model_type_ = std::move(index->model_type);
  for (const auto& [name, spec] : index->components.items()) {
    if (!spec.is_array() || spec.size() < 2 || spec[1].is_null()) {
      continue;
    }
    // FLUX.3 loads its tokenizer from text_encoder and takes a full caption
    // without the external prompt upsampler.
    if (model_type_ == "Flux3DistilledModularPipeline" &&
        (name == "tokenizer" || name == "prompt_upsampler" ||
         name == "prompt_upsampler_processor")) {
      continue;
    }
    CHECK(spec[1].is_string()) << "Invalid component type for " << name;
    const std::string& subfolder =
        model_type_ == "MiniMaxH3ImagePipeline"
            ? spec.at(2).at("subfolder").get_ref<const std::string&>()
            : name;
    const auto path = root / subfolder;
    CHECK(std::filesystem::is_directory(path))
        << "Missing DiT component directory " << path;
    name_to_loader_.emplace(
        name,
        std::make_unique<DiTFolderLoader>(
            path.string(), name, spec[1].get<std::string>()));
  }
}

std::unique_ptr<DiTFolderLoader> DiTModelLoader::take_component_loader(
    const std::string& component) {
  auto node = name_to_loader_.extract(component);
  CHECK(!node.empty()) << "Loader not found, component: " << component;
  return std::move(node.mapped());
}

const xllm::QuantArgs& DiTModelLoader::get_quant_args(
    const std::string& component) const {
  const auto it = name_to_loader_.find(component);
  CHECK(it != name_to_loader_.end()) << "Missing component: " << component;
  return it->second->quant_args();
}

std::string DiTModelLoader::get_torch_dtype() const {
  const auto transformer = name_to_loader_.find("transformer");
  return transformer == name_to_loader_.end() ? ""
                                              : transformer->second->dtype();
}

}  // namespace xllm_omni
