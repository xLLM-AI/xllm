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

#include "core/framework/model_loader/hf_model_args.h"

#include <glog/logging.h>

#include <boost/algorithm/string.hpp>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <regex>
#include <utility>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/quantization/quant_args.h"
#include "core/platform/platform.h"
#include "core/util/json_reader.h"
#include "core/util/utils.h"
#include "models/model_registry.h"

namespace xllm {

namespace {

constexpr int64_t kCompressedBits4 = 4;
constexpr int64_t kCompressedBits8 = 8;

bool resolve_attention_layer_types(ModelArgs& args) {
  auto& layer_types = args.layer_types();
  const int64_t num_layers = args.n_layers();
  if (num_layers <= 0 || num_layers > std::numeric_limits<int32_t>::max()) {
    LOG(ERROR) << "Invalid model layer count " << num_layers;
    return false;
  }
  const std::string& model_type = args.model_type();
  const bool qwen = is_qwen3_5_target_model_type(model_type) ||
                    is_qwen3_5_mtp_model_type(model_type) ||
                    model_type == "qwen3_next";
  if (layer_types.empty()) {
    if (qwen || args.full_attention_interval() > 1) {
      std::vector<std::string> resolved;
      resolved.reserve(static_cast<size_t>(num_layers));
      for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
        resolved.emplace_back(is_linear_attention_layer(args, layer_id)
                                  ? "linear_attention"
                                  : "full_attention");
      }
      layer_types = std::move(resolved);
    }
    return true;
  }
  if (static_cast<int64_t>(layer_types.size()) != num_layers) {
    LOG(ERROR) << "layer_types for " << model_type << " must contain "
               << num_layers << " entries, got " << layer_types.size();
    return false;
  }

  const bool glm = is_glm5_next_target_model_type(model_type) ||
                   model_type == "glm5_next_mtp";
  for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
    std::string& label = layer_types[layer_id];
    const auto kind = parse_attention_layer_kind(label);
    if (!kind) {
      LOG(ERROR) << "Unsupported layer_types entry for " << model_type
                 << " at layer " << layer_id << ": " << label;
      return false;
    }
    // Native decoders classify paged aliases alike. Python decoders expect
    // the model's canonical label when selecting the attention implementation.
    if (*kind == AttentionLayerKind::FULL) {
      if (glm) {
        label = "deepseek_sparse_attention";
      } else if (qwen) {
        label = "full_attention";
      }
    }
  }
  return true;
}

bool validate_indexer_layers(const ModelArgs& args) {
  if (!has_dsa_indexer(args) || !args.indexer_enabled_layers().empty() ||
      is_deepseek_v4_family(args.model_type())) {
    return true;
  }
  const auto count = static_cast<size_t>(args.n_layers());
  if (uses_explicit_indexer_types(args)) {
    const auto& types = args.indexer_types();
    if (types.size() < count) {
      LOG(ERROR) << "indexer_types must cover every active layer";
      return false;
    }
    for (size_t id = 0; id < count; ++id) {
      if (types[id] != "full" && types[id] != "shared") {
        LOG(ERROR) << "Unknown indexer type at layer " << id << ": "
                   << types[id];
        return false;
      }
    }
  } else if (const auto& pattern = args.index_topk_pattern();
             !pattern.empty()) {
    if (pattern.size() != count ||
        pattern.find_first_not_of("FfSs") != std::string::npos) {
      LOG(ERROR) << "index_topk_pattern requires one F or S per layer";
      return false;
    }
  } else if (args.index_topk_freq() > 1 && args.index_skip_topk_offset() < 0) {
    LOG(ERROR) << "index_skip_topk_offset must be non-negative";
    return false;
  }

  // A linear layer cannot supply top-k to the first sparse attention layer.
  for (int32_t id = 0; id < args.n_layers(); ++id) {
    if (is_full_attention_layer(args, id)) {
      if (is_shared_indexer_layer(args, id)) {
        LOG(ERROR) << "Shared indexer has no preceding full layer at " << id;
        return false;
      }
      break;
    }
  }
  return true;
}

std::optional<int64_t> supported_compressed_bits(const nlohmann::json& bits) {
  const double numeric = bits.get<double>();
  if (!std::isfinite(numeric)) {
    return std::nullopt;
  }
  const double truncated = std::trunc(numeric);
  if (truncated == kCompressedBits4) {
    return kCompressedBits4;
  }
  if (truncated == kCompressedBits8) {
    return kCompressedBits8;
  }
  return std::nullopt;
}

bool is_compressed_tensors_fp8_scheme(const nlohmann::json& config) {
  auto type_it = config.find("type");
  auto num_bits_it = config.find("num_bits");
  return type_it != config.end() && !type_it->is_null() &&
         num_bits_it != config.end() && !num_bits_it->is_null() &&
         boost::iequals(type_it->get<std::string>(), "float") &&
         supported_compressed_bits(*num_bits_it) == kCompressedBits8;
}

const nlohmann::json* get_compressed_tensors_config(
    const JsonReader& reader,
    const std::string& config_key) {
  const auto quant_method =
      reader.value<std::string>(config_key + ".quant_method");
  if (!quant_method.has_value() ||
      !boost::iequals(*quant_method, "compressed-tensors")) {
    return nullptr;
  }

  const nlohmann::json* quant_config = reader.resolve(config_key);
  if (quant_config == nullptr || !quant_config->is_object()) {
    LOG(ERROR) << config_key << " must be an object for "
               << "compressed-tensors quantization.";
    return nullptr;
  }
  return quant_config;
}

std::optional<int64_t> compressed_int_scheme_bits(const nlohmann::json& scheme,
                                                  bool expected_dynamic) {
  const auto type_it = scheme.find("type");
  const auto bits_it = scheme.find("num_bits");
  const auto dynamic_it = scheme.find("dynamic");
  const bool dynamic = dynamic_it != scheme.end() && !dynamic_it->is_null() &&
                       dynamic_it->get<bool>();
  return type_it != scheme.end() && type_it->is_string() &&
                 boost::iequals(type_it->get<std::string>(), "int") &&
                 bits_it != scheme.end() && !bits_it->is_null() &&
                 dynamic == expected_dynamic
             ? supported_compressed_bits(*bits_it)
             : std::nullopt;
}

bool load_ct_int_config(const nlohmann::json& config, QuantArgs& args) {
  if ((config.contains("kv_cache_scheme") &&
       !config.at("kv_cache_scheme").is_null()) ||
      (config.contains("transform_config") &&
       !config.at("transform_config").is_null() &&
       !config.at("transform_config").empty())) {
    LOG(ERROR) << "Unsupported compressed-tensors KV-cache or transform scheme";
    return false;
  }
  std::vector<CompressedQuantGroup> groups;
  groups.reserve(config.at("config_groups").size());
  for (const auto& [name, group] : config.at("config_groups").items()) {
    if (!group.is_object() || !group.contains("weights") ||
        !group.at("weights").is_object() ||
        !group.contains("input_activations") ||
        !group.at("input_activations").is_object()) {
      LOG(ERROR) << "Invalid compressed-tensors group: " << name;
      return false;
    }
    const auto& weights = group.at("weights");
    const auto& activations = group.at("input_activations");
    CompressedQuantGroup scheme;
    scheme.bits =
        compressed_int_scheme_bits(weights, /*expected_dynamic=*/false)
            .value_or(0);
    scheme.preserve_smooth = weights.value("preserve_smooth", false);
    const bool w4 = scheme.bits == kCompressedBits4;
    const std::string format =
        group.value("format", config.value("format", "int-quantized"));
    if ((scheme.bits != kCompressedBits4 && scheme.bits != kCompressedBits8) ||
        compressed_int_scheme_bits(activations, /*expected_dynamic=*/true) !=
            kCompressedBits8 ||
        format != (w4 ? "int4-le-pack-quantized" : "int-quantized") ||
        !weights.value("symmetric", true) ||
        !activations.value("symmetric", true) ||
        weights.value("strategy", "channel") != (w4 ? "group" : "channel") ||
        activations.value("strategy", "token") != "token" ||
        activations.value("preserve_smooth", false) ||
        (group.contains("output_activations") &&
         !group.at("output_activations").is_null())) {
      LOG(ERROR) << "Unsupported compressed-tensors integer scheme: " << name;
      return false;
    }
    if (w4) {
      constexpr int64_t kW4A8GroupSize = 128;
      if (!weights.contains("group_size") ||
          weights.at("group_size") != kW4A8GroupSize) {
        LOG(ERROR) << "Compressed-tensors W4A8 requires group_size="
                   << kW4A8GroupSize << ": " << name;
        return false;
      }
      scheme.group_size = kW4A8GroupSize;
    }
    scheme.targets = group.value("targets", std::vector<std::string>{"Linear"});
    if (scheme.targets.empty()) {
      LOG(ERROR) << "Empty compressed-tensors targets: " << name;
      return false;
    }
    for (const auto& target : scheme.targets) {
      if (target.rfind("re:", 0) != 0) {
        continue;
      }
      try {
        const std::regex pattern(target.substr(3));
      } catch (const std::regex_error& error) {
        LOG(ERROR) << "Invalid compressed-tensors target: " << target << ": "
                   << error.what();
        return false;
      }
    }
    groups.emplace_back(std::move(scheme));
  }
  if (groups.empty()) {
    LOG(ERROR) << "Compressed-tensors config_groups is empty";
    return false;
  }
  args.compressed_groups() = std::move(groups);
  args.bits() = kCompressedBits8;
  args.is_sym() = true;
  args.activation_dynamic() = true;
  args.is_compressed_tensors_w8a8_dynamic() = true;
  return true;
}

bool load_ct_quant_config(const nlohmann::json& config, QuantArgs& quant_args) {
  quant_args.quant_method() = "compressed-tensors";
  quant_args.ignored_modules() =
      config.value("ignore", std::vector<std::string>{});
  auto config_groups_it = config.find("config_groups");
  if (config_groups_it == config.end() || !config_groups_it->is_object()) {
    LOG(ERROR) << "config_groups must be an object for "
               << "compressed-tensors quantization.";
    return false;
  }

  if (config.value("format", "int-quantized") == "mixed-precision") {
    return load_ct_int_config(config, quant_args);
  }

  for (const auto& [group_name, group] : config_groups_it->items()) {
    if (!group.is_object()) {
      continue;
    }

    auto weights_it = group.find("weights");
    auto input_activations_it = group.find("input_activations");
    if (weights_it == group.end() || input_activations_it == group.end() ||
        !weights_it->is_object() || !input_activations_it->is_object()) {
      continue;
    }

    if (!is_compressed_tensors_fp8_scheme(*weights_it) ||
        !is_compressed_tensors_fp8_scheme(*input_activations_it)) {
      if (compressed_int_scheme_bits(*weights_it, /*expected_dynamic=*/false)
              .has_value() &&
          compressed_int_scheme_bits(*input_activations_it,
                                     /*expected_dynamic=*/true) ==
              kCompressedBits8) {
        return load_ct_int_config(config, quant_args);
      }
      continue;
    }

    quant_args.quant_method() = kQuantMethodFp8;
    quant_args.bits() = kCompressedBits8;
    quant_args.moe_weight_bits() = kCompressedBits8;

    auto dynamic_it = input_activations_it->find("dynamic");
    if (dynamic_it != input_activations_it->end() && !dynamic_it->is_null()) {
      quant_args.activation_dynamic() = dynamic_it->get<bool>();
    }
    if (quant_args.activation_dynamic() && !Platform::is_dcu()) {
      LOG(ERROR) << "Compressed-tensors dynamic FP8 requires DCU.";
      return false;
    }
    return true;
  }

  LOG(ERROR) << "Failed to find a supported FP8 or dynamic INT8 scheme in "
                "compressed-tensors config_groups";
  return false;
}

bool validate_smoothquant_mixed_w4a8(const JsonReader& reader,
                                     QuantArgs& quant_args) {
  const auto expert_weight_precision =
      reader.value<std::string>("quantization_config.expert_weight_precision");
  const int64_t experts_weight_bits =
      reader.value_or<int64_t>("quantization_config.experts_weight_bits", 0);

  const bool is_w4a8 = (expert_weight_precision.has_value() &&
                        boost::iequals(*expert_weight_precision, "int4")) ||
                       experts_weight_bits == 4;
  if (!is_w4a8) {
    return true;
  }

  quant_args.moe_weight_bits() = 4;

  if (!quant_args.only_expert_per_group()) {
    LOG(ERROR) << "DeepSeek mixed W4A8 requires "
                  "quantization_config.only_expert_per_group=true.";
    return false;
  }
  if (quant_args.quant_method() != "smoothquant") {
    LOG(ERROR) << "DeepSeek mixed W4A8 only supports "
                  "quant_method=smoothquant.";
    return false;
  }
  if (quant_args.bits() != 8) {
    LOG(ERROR) << "DeepSeek mixed W4A8 requires quantization_config.bits=8, "
               << "but got bits=" << quant_args.bits();
    return false;
  }

  const auto weight_precision =
      reader.value<std::string>("quantization_config.weight_precision");
  if (weight_precision.has_value() &&
      !boost::iequals(*weight_precision, "int8")) {
    LOG(ERROR) << "DeepSeek mixed W4A8 requires weight_precision=int8, but got "
               << *weight_precision;
    return false;
  }

  const auto activation_precision =
      reader.value<std::string>("quantization_config.activation_precision");
  if (activation_precision.has_value() &&
      !boost::iequals(*activation_precision, "int8")) {
    LOG(ERROR)
        << "DeepSeek mixed W4A8 requires activation_precision=int8, but got "
        << *activation_precision;
    return false;
  }

  const auto expert_activation_precision = reader.value<std::string>(
      "quantization_config.expert_activation_precision");
  if (expert_activation_precision.has_value() &&
      !boost::iequals(*expert_activation_precision, "int8")) {
    LOG(ERROR) << "DeepSeek mixed W4A8 requires "
                  "expert_activation_precision=int8, but got "
               << *expert_activation_precision;
    return false;
  }
  return true;
}

void lift_speculators_config(nlohmann::json& config) {
  if (!config.contains("speculators_model_type") ||
      !config.contains("transformer_layer_config")) {
    return;
  }
  const auto& tlc = config["transformer_layer_config"];
  if (tlc.is_object()) {
    for (const auto& [key, value] : tlc.items()) {
      if (!value.is_null() && !config.contains(key)) {
        config[key] = value;
      }
    }
  }
  if (config.contains("rope_parameters") &&
      config["rope_parameters"].is_object()) {
    const auto& rope = config["rope_parameters"];
    if (rope.contains("rope_theta") && !config.contains("rope_theta")) {
      config["rope_theta"] = rope["rope_theta"];
    }
    if (rope.contains("factor") && !config.contains("rope_scaling")) {
      config["rope_scaling"] = rope;
    }
  }
}

}  // namespace

bool load_quant_cfg(const JsonReader& reader, QuantArgs& quant_args) {
  if (!reader.contains("quantization_config") &&
      !reader.contains("compression_config")) {
    return true;
  }

  quant_args.only_expert_per_group() =
      reader.value_or<bool>("quantization_config.only_expert_per_group", false);

  if (auto v = reader.value<std::string>("quantization_config.quant_method")) {
    quant_args.quant_method() = v.value();
  }
  const nlohmann::json* ct_config =
      get_compressed_tensors_config(reader, "quantization_config");
  if (ct_config == nullptr) {
    ct_config = get_compressed_tensors_config(reader, "compression_config");
  }
  if (ct_config != nullptr) {
    return load_ct_quant_config(*ct_config, quant_args);
  }
  if (auto v = reader.value<int64_t>("quantization_config.bits")) {
    quant_args.bits() = v.value();
    quant_args.moe_weight_bits() = v.value();
  }
  if (auto v = reader.value<int64_t>("quantization_config.group_size")) {
    quant_args.group_size() = v.value();
  }
  if (auto v = reader.value<bool>("quantization_config.desc_act")) {
    quant_args.desc_act() = v.value();
  }
  if (auto v = reader.value<bool>("quantization_config.sym")) {
    quant_args.is_sym() = v.value();
  }
  if (auto v =
          reader.value<std::string>("quantization_config.activation_scheme")) {
    std::string activation_scheme = v.value();
    if (boost::iequals(activation_scheme, "static")) {
      quant_args.activation_dynamic() = false;
    } else if (boost::iequals(activation_scheme, "dynamic")) {
      quant_args.activation_dynamic() = true;
    } else {
      LOG(ERROR) << "quantization_config.activation_scheme only support "
                    "dynamic and static.";
      return false;
    }
  }
  if (auto v = reader.value<std::string>("quantization_config.fmt")) {
    // TODO(liangzhiwei20): check fp8 quantization format
    quant_args.fmt() = v.value();
  }
  if (const auto* block_size =
          reader.resolve("quantization_config.weight_block_size")) {
    quant_args.weight_block_size() = block_size->get<std::vector<int64_t>>();
  }

  return validate_smoothquant_mixed_w4a8(reader, quant_args);
}

bool load_hf_model_args(const std::filesystem::path& model_weights_path,
                        const std::string& backend,
                        ModelArgs* args,
                        JsonReader* checkpoint_config,
                        const std::string& extension_impl) {
  JsonReader local_reader;
  JsonReader& reader = checkpoint_config ? *checkpoint_config : local_reader;
  const std::filesystem::path args_file_path =
      model_weights_path / "config.json";
  if (!reader.parse(args_file_path.string())) {
    LOG(ERROR) << "Failed to parse model args file: " << args_file_path;
    return false;
  }

  auto& config = reader.mutable_data();
  if (const auto type = config.find(/*key=*/"speculators_model_type");
      type != config.end() && *type == "eagle3") {
    const auto layer_it = config.find(/*key=*/"transformer_layer_config");
    CHECK(layer_it != config.end() && layer_it->is_object())
        << "speculators eagle3 draft config requires a "
           "transformer_layer_config object";
    const std::string layer_model_type =
        layer_it->value(/*key=*/"model_type", /*default_value=*/"");
    const bool layer_use_qk_norm =
        layer_it->value(/*key=*/"use_qk_norm", layer_model_type == "qwen3");
    config["model_type"] = "qwen3_eagle3";
    if (!config.contains(/*key=*/"use_qk_norm")) {
      config["use_qk_norm"] = layer_use_qk_norm;
    }
  }

  const ModelLoadMode mode = model_load_mode(backend);
  const std::string model_type =
      get_model_type(reader, model_weights_path, mode);

  std::string resolved_model_type;
  std::string error_message;
  if (!resolve_model_registration_name(
          model_type, &resolved_model_type, &error_message)) {
    LOG(ERROR) << error_message;
    return false;
  }

  const auto model_args_loader =
      ModelRegistry::get_model_args_loader(resolved_model_type);
  if (model_args_loader == nullptr) {
    LOG(ERROR) << "Failed to find model args loader for model type "
               << resolved_model_type;
    return false;
  }
  if (!config.contains(/*key=*/"torch_dtype") &&
      config.contains(/*key=*/"dtype")) {
    config["torch_dtype"] = config["dtype"];
  }
  lift_speculators_config(config);
  if (!model_args_loader(reader, args)) {
    LOG(ERROR) << "Failed to load model args for model type "
               << resolved_model_type;
    return false;
  }
  if (!resolve_attention_layer_types(*args)) {
    return false;
  }
  if (args->index_n_heads() < 0) {
    LOG(ERROR) << "index_n_heads must be non-negative, got "
               << args->index_n_heads();
    return false;
  }
  if (args->model_type().ends_with("_mtp") && has_dsa_indexer(*args)) {
    // Exported MTP checkpoints can use S to signal reuse between steps.
    args->indexer_types(std::vector<std::string>(args->n_layers(), "full"));
  } else if (!validate_indexer_layers(*args)) {
    return false;
  }
  if (has_linear_attention_layers(*args) &&
      (args->linear_key_head_dim() <= 0 ||
       args->linear_value_head_dim() <= 0)) {
    LOG(ERROR) << "Linear attention requires positive key and value head "
                  "dimensions for model type "
               << resolved_model_type;
    return false;
  }
  args->layers_to_capture(reader.value_or<std::vector<int32_t>>(
      std::vector<std::string>{"text_config.layers_to_capture",
                               "layers_to_capture"},
      args->layers_to_capture()));
  args->supports_multimodal(
      supports_multimodal(resolved_model_type, mode, extension_impl));
  args->enable_mla(should_enable_mla(model_type, backend));

  return true;
}

namespace {

void load_vision_preprocessor_args(const JsonReader& reader,
                                   bool is_video,
                                   ModelArgs& args) {
  const auto* processor =
      reader.resolve(is_video ? "video_processor" : "image_processor");
  const auto resolve_field = [&](const std::string& key) {
    if (processor != nullptr) {
      if (const auto* value = JsonReader::resolve_path(*processor, key)) {
        return value;
      }
    }
    return reader.resolve(key);
  };
  const auto field = [&](std::initializer_list<const char*> keys,
                         auto default_value) {
    for (const char* key : keys) {
      if (const auto* value = resolve_field(key);
          value != nullptr && !value->is_null() && !value->is_object()) {
        return value->get<decltype(default_value)>();
      }
    }
    return default_value;
  };
  const auto load_array = [&](const std::string& key,
                              std::vector<double>& result) {
    if (const auto* value = resolve_field(key);
        value != nullptr && value->is_array()) {
      result = value->get<std::vector<double>>();
    }
  };

  if (is_video) {
    args.mm_video_shortest_edge() =
        field(/*keys=*/{"size.shortest_edge"}, /*default_value=*/0);
    args.mm_video_longest_edge() =
        field(/*keys=*/{"size.longest_edge"}, /*default_value=*/0);
    load_array(/*key=*/"image_mean", args.mm_video_normalize_mean());
    load_array(/*key=*/"image_std", args.mm_video_normalize_std());
    args.mm_video_patch_size() =
        field(/*keys=*/{"patch_size"}, /*default_value=*/0);
    args.mm_video_temporal_patch_size() =
        field(/*keys=*/{"temporal_patch_size"}, /*default_value=*/0);
    args.mm_video_merge_size() =
        field(/*keys=*/{"merge_size"}, /*default_value=*/0);
    args.mm_video_do_rescale() =
        field(/*keys=*/{"do_rescale"}, /*default_value=*/false);
    args.mm_video_min_tokens() =
        field(/*keys=*/{"min_image_tokens"}, /*default_value=*/0);
    args.mm_video_max_tokens() =
        field(/*keys=*/{"max_image_tokens"}, /*default_value=*/0);
    return;
  }

  args.mm_image_do_center_crop() =
      field(/*keys=*/{"do_center_crop"}, /*default_value=*/false);
  args.mm_image_crop_height_size() =
      field(/*keys=*/{"crop_size.height"}, /*default_value=*/335);
  args.mm_image_crop_width_size() =
      field(/*keys=*/{"crop_size.width"}, /*default_value=*/335);
  args.mm_image_do_resize() =
      field(/*keys=*/{"do_resize"}, /*default_value=*/false);
  args.mm_image_resize_shortest_edge() =
      field(/*keys=*/{"size.shortest_edge"}, /*default_value=*/335);
  args.mm_image_resample() =
      field(/*keys=*/{"resample"}, /*default_value=*/335);
  args.mm_image_do_rescale() =
      field(/*keys=*/{"do_rescale"}, /*default_value=*/false);
  args.mm_image_rescale_factor() =
      field(/*keys=*/{"rescale_factor"}, /*default_value=*/0.0);
  args.mm_image_do_normalize() =
      field(/*keys=*/{"do_normalize"}, /*default_value=*/false);
  load_array(/*key=*/"image_mean", args.mm_image_normalize_mean());
  load_array(/*key=*/"image_std", args.mm_image_normalize_std());
  load_array(/*key=*/"norm_mean", args.mm_image_normalize_mean());
  load_array(/*key=*/"norm_std", args.mm_image_normalize_std());
  args.mm_image_shortest_edge() =
      field(/*keys=*/{"size.shortest_edge"}, /*default_value=*/0);
  args.mm_image_longest_edge() =
      field(/*keys=*/{"size.longest_edge"}, /*default_value=*/0);
  args.mm_image_min_pixels() =
      field(/*keys=*/{"min_pixels"}, /*default_value=*/0);
  args.mm_image_max_pixels() =
      field(/*keys=*/{"max_pixels"}, /*default_value=*/0);
  args.mm_image_min_tokens() =
      field(/*keys=*/{"min_image_tokens"}, /*default_value=*/0);
  args.mm_image_max_tokens() =
      field(/*keys=*/{"max_image_tokens"}, /*default_value=*/0);
  args.mm_image_patch_size() =
      field(/*keys=*/{"patch_size"}, /*default_value=*/0);
  args.mm_image_temporal_patch_size() =
      field(/*keys=*/{"temporal_patch_size"}, /*default_value=*/0);
  args.mm_image_merge_size() = field(
      /*keys=*/{"merge_size",
                "img_token_compression_config.spatial_merge_size"},
      /*default_value=*/0);
  args.mm_image_feature_size() =
      field(/*keys=*/{"image_feature_size"}, /*default_value=*/0);
  args.mm_scale_resolution() =
      field(/*keys=*/{"scale_resolution"}, /*default_value=*/0);
  args.mm_slice_mode() =
      field(/*keys=*/{"slice_mode"}, /*default_value=*/false);
  args.mm_use_image_id() =
      field(/*keys=*/{"use_image_id"}, /*default_value=*/false);
}

}  // namespace

void load_hf_preprocessor_args(const std::filesystem::path& model_weights_path,
                               ModelArgs& args) {
  JsonReader image;
  JsonReader video;
  JsonReader shared;
  const bool has_image =
      image.parse((model_weights_path / "preprocessor_config.json").string());
  const bool has_video = video.parse(
      (model_weights_path / "video_preprocessor_config.json").string());
  const bool has_shared =
      (!has_image || !has_video) &&
      shared.parse((model_weights_path / "processor_config.json").string());
  if (has_image || has_shared) {
    load_vision_preprocessor_args(has_image ? image : shared,
                                  /*is_video=*/false,
                                  args);
  }
  if (has_video || has_shared) {
    load_vision_preprocessor_args(has_video ? video : shared,
                                  /*is_video=*/true,
                                  args);
  }
}

}  // namespace xllm
