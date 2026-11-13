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

#include "model_registry.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_set>
#include <utility>

#include "core/common/extension_registry.h"
#include "core/common/options.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/platform/platform.h"
#include "llm/py_causal_lm.h"
#include "models.h"
#include "processors/cacheable_multimodal_processor.h"
#include "processors/multimodal_processor_pipeline.h"
#include "processors/text_prompt_processor.h"

namespace {

// Safe logging macro to avoid crashes during static initialization
#define SAFE_LOG_WARNING(message)                       \
  do {                                                  \
    if (google::IsGoogleLoggingInitialized()) {         \
      LOG(WARNING) << message;                          \
    } else {                                            \
      std::cerr << "WARNING: " << message << std::endl; \
    }                                                   \
  } while (0)

#define SAFE_LOG_ERROR(message)                       \
  do {                                                \
    if (google::IsGoogleLoggingInitialized()) {       \
      LOG(ERROR) << message;                          \
    } else {                                          \
      std::cerr << "ERROR: " << message << std::endl; \
    }                                                 \
  } while (0)

#define SAFE_LOG_INFO(message)                       \
  do {                                               \
    if (google::IsGoogleLoggingInitialized()) {      \
      LOG(INFO) << message;                          \
    } else {                                         \
      std::cerr << "INFO: " << message << std::endl; \
    }                                                \
  } while (0)

}  // anonymous namespace

namespace xllm {

int32_t load_sliding_window(const JsonReader& json,
                            std::optional<int32_t> enabled_default_window,
                            std::initializer_list<const char*> window_keys,
                            int32_t default_window) {
  for (const char* key : {"use_sliding_window",
                          "text_config.use_sliding_window",
                          "transformer_layer_config.use_sliding_window"}) {
    const auto* enabled = json.resolve(key);
    if (enabled == nullptr || enabled->is_null() || enabled->is_object()) {
      continue;
    }
    if (!enabled->is_boolean() || !enabled->get<bool>()) {
      return default_window;
    }
    default_window = enabled_default_window.value_or(default_window);
    break;
  }
  for (const char* key : window_keys) {
    if (const auto window = json.value<int32_t>(key)) {
      return std::max(/*a=*/0, *window);
    }
  }
  return default_window;
}

namespace {

std::string canonical_model_impl(std::string model_impl) {
  if (model_impl.empty() || model_impl == "auto" || model_impl == "native" ||
      model_impl == "cpp") {
    return "native";
  }
  if (ModelConfig::is_python_model_impl(model_impl)) {
    return "python";
  }
  return model_impl;
}

constexpr char kCausalLMComponent[] = "causal_lm";

#if defined(USE_NPU)
constexpr char kAutoBackend[] = "AUTO";
constexpr char kTorchBackend[] = "TORCH";

#endif

bool validate_implementation_selection(const ModelContext& context) {
  const std::string model_impl = canonical_model_impl(context.get_model_impl());
  if (model_impl != "native" && model_impl != "python") {
    LOG(ERROR) << "Unsupported model_impl=" << context.get_model_impl()
               << "; use extension_impl to select a native extension family";
    return false;
  }
  const std::string& extension_impl = context.get_extension_impl();
  if (!extension_impl.empty() &&
      !ExtensionRegistry::get_instance().has_implementation(extension_impl)) {
    LOG(ERROR) << "Unknown extension_impl=" << extension_impl;
    return false;
  }
  return true;
}

}  // namespace

bool resolve_model_registration(const std::string& model_type,
                                const std::string& requested_npu_kernel_backend,
                                std::string* effective_npu_kernel_backend,
                                std::string* resolved_name,
                                std::string* error_message) {
  return resolve_model_registration(model_type,
                                    requested_npu_kernel_backend,
                                    /*extension_impl=*/"",
                                    /*multimodal=*/false,
                                    effective_npu_kernel_backend,
                                    resolved_name,
                                    error_message);
}

bool resolve_model_registration(const std::string& model_type,
                                const std::string& requested_npu_kernel_backend,
                                const std::string& extension_impl,
                                bool multimodal,
                                std::string* effective_npu_kernel_backend,
                                std::string* resolved_name,
                                std::string* error_message) {
  if (resolved_name == nullptr) {
    if (error_message != nullptr) {
      *error_message = "resolved_name must not be null";
    }
    return false;
  }

  const std::string canonical_model_type =
      canonical_model_registration_name(model_type);

#if defined(USE_NPU)
  if (!extension_impl.empty()) {
    const auto& extensions = ExtensionRegistry::get_instance();
    if (!extensions.has_implementation(extension_impl)) {
      if (error_message != nullptr) {
        *error_message = "Unknown extension_impl=" + extension_impl;
      }
      return false;
    }
    if (ModelRegistry::has_causal_extension(extension_impl, multimodal) &&
        !ModelRegistry::get_causal_factory(
            canonical_model_type, extension_impl, multimodal)) {
      if (error_message != nullptr) {
        *error_message = "Missing causal_lm extension for model type: " +
                         canonical_model_type +
                         " with extension_impl=" + extension_impl;
      }
      return false;
    }
  }

  const std::string backend = requested_npu_kernel_backend.empty()
                                  ? kAutoBackend
                                  : requested_npu_kernel_backend;
  if (backend != kAutoBackend && backend != kTorchBackend) {
    if (error_message != nullptr) {
      *error_message = "Unsupported --npu_kernel_backend=" + backend +
                       ". Supported values: AUTO, TORCH.";
    }
    return false;
  }

  if (effective_npu_kernel_backend != nullptr) {
    *effective_npu_kernel_backend = kTorchBackend;
  }
  *resolved_name = canonical_model_type;
  return true;
#else
  *resolved_name = canonical_model_type;
  return true;
#endif
}

#if defined(USE_NPU)
void resolve_npu_kernel_backend(Options* options) {
  CHECK(options != nullptr) << "options must not be null";

  // Python executors use the Torch kernel implementation.
  if (ModelConfig::is_python_model_impl(options->model_impl())) {
    options->npu_kernel_backend("TORCH");
    KernelConfig::get_instance().npu_kernel_backend("TORCH");
    LOG(INFO) << "Forced npu_kernel_backend=TORCH for python model_impl";
    return;
  }

  const std::string model_type =
      get_model_type(options->model_path(), options->multimodal());
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;
  if (!resolve_model_registration(model_type,
                                  options->npu_kernel_backend(),
                                  options->extension_impl(),
                                  options->multimodal(),
                                  &effective_backend,
                                  &resolved_name,
                                  &error_message)) {
    LOG(FATAL) << error_message;
  }

  options->npu_kernel_backend(effective_backend);
  KernelConfig::get_instance().npu_kernel_backend(effective_backend);
  LOG(INFO) << "Resolved npu_kernel_backend=" << effective_backend
            << " for model_type=" << model_type;
}
#endif

int64_t get_npu_linear_state_cache_block_limit(const std::string& model_type) {
#if defined(USE_NPU)
  if (is_qwen3_5_target_model_type(model_type) ||
      is_qwen3_5_mtp_model_type(model_type)) {
    return 1024;
  }
#endif
  return 0;
}

bool resolve_model_registration_name(const std::string& model_type,
                                     std::string* resolved_name,
                                     std::string* error_message) {
#if defined(USE_NPU)
  return resolve_model_registration(
      model_type,
      ::xllm::KernelConfig::get_instance().npu_kernel_backend(),
      nullptr,
      resolved_name,
      error_message);
#else
  return resolve_model_registration(
      model_type, "", nullptr, resolved_name, error_message);
#endif
}

bool is_npu_model_cp_capable(const std::string& resolved_name) {
  static const std::unordered_set<std::string> kCpCapableModels = {
      "deepseek_v4", "deepseek_v4_mtp"};
  return kCpCapableModels.contains(resolved_name);
}

bool is_mlu_model_cp_capable(const std::string& resolved_name) {
  static const std::unordered_set<std::string> kCpCapableModels = {
      "deepseek_v4",
      "glm_moe_dsa",
  };
  return kCpCapableModels.contains(resolved_name);
}

ModelRegistry* ModelRegistry::get_instance() {
  static ModelRegistry registry;

  return &registry;
}

bool ModelRegistry::register_causal_factory(
    std::string name,
    std::string implementation,
    bool multimodal,
    CausalLMFactory factory,
    int32_t priority,
    MultimodalProcessorFactory processor_factory) {
  CHECK(factory != nullptr) << "Cannot register an empty causal model factory";
  implementation = canonical_model_impl(std::move(implementation));
  auto& factories =
      get_instance()->causal_factories_[multimodal][implementation];
  const auto it = factories.find(name);
  if (it != factories.end() && priority <= it->second.priority) {
    return false;
  }

  if (implementation != "native" && implementation != "python") {
    ExtensionRegistry::get_instance().register_implementation(
        std::move(implementation), kCausalLMComponent);
  }
  factories.insert_or_assign(
      std::move(name),
      CausalLMRegistration{
          std::move(factory), std::move(processor_factory), priority});
  return true;
}

void ModelRegistry::register_multimodal_processor_factory(
    const std::string& name,
    MultimodalProcessorFactory factory) {
  ModelRegistry* instance = get_instance();

  if (instance->model_registry_[name].multimodal_processor_factory != nullptr) {
    SAFE_LOG_WARNING("multimodal processor factory for "
                     << name << " already registered.");
  } else {
    instance->model_registry_[name].multimodal_processor_factory =
        std::move(factory);
  }
}

void ModelRegistry::register_model_args_loader(const std::string& name,
                                               ModelArgsLoader loader) {
  ModelRegistry* instance = get_instance();

  if (instance->model_registry_[name].model_args_loader != nullptr) {
    SAFE_LOG_WARNING("model args loader for " << name
                                              << " already registered.");
  } else {
    instance->model_registry_[name].model_args_loader = loader;
  }
}

void ModelRegistry::register_tokenizer_args_loader(const std::string& name,
                                                   TokenizerArgsLoader loader) {
  ModelRegistry* instance = get_instance();

  if (instance->model_registry_[name].tokenizer_args_loader != nullptr) {
    SAFE_LOG_WARNING("tokenizer args loader for " << name
                                                  << " already registered.");
  } else {
    instance->model_registry_[name].tokenizer_args_loader = loader;
  }
}

CausalLMFactory ModelRegistry::get_causal_factory(
    const std::string& name,
    const std::string& implementation,
    bool multimodal) {
  const auto& implementations = get_instance()->causal_factories_[multimodal];
  const auto it = implementations.find(canonical_model_impl(implementation));
  if (it == implementations.end()) {
    return nullptr;
  }
  const auto registration = it->second.find(name);
  return registration == it->second.end() ? nullptr
                                          : registration->second.factory;
}

bool ModelRegistry::has_causal_extension(const std::string& implementation,
                                         bool multimodal) {
  return ExtensionRegistry::get_instance().has_implementation(
             implementation, kCausalLMComponent) &&
         get_instance()->causal_factories_[multimodal].contains(implementation);
}

MultimodalProcessorFactory ModelRegistry::get_multimodal_processor_factory(
    const std::string& name,
    const std::string& extension_impl,
    const std::string& model_impl) {
  const auto& implementations = get_instance()->causal_factories_[true];
  const auto processor_impl =
      !extension_impl.empty() &&
              has_causal_extension(extension_impl, /*multimodal=*/true)
          ? extension_impl
          : canonical_model_impl(model_impl);
  for (const auto& key : {processor_impl, std::string(/*s=*/"native")}) {
    if (key.empty()) {
      continue;
    }
    auto it = implementations.find(key);
    if (it == implementations.end()) {
      continue;
    }
    auto registration = it->second.find(name);
    if (registration != it->second.end() &&
        registration->second.processor_factory_) {
      return registration->second.processor_factory_;
    }
  }
  ModelRegistry* instance = get_instance();
  const auto it = instance->model_registry_.find(name);
  return it == instance->model_registry_.end()
             ? nullptr
             : it->second.multimodal_processor_factory;
}

void ModelRegistry::register_speech_model_factory(const std::string& name,
                                                  SpeechModelFactory factory) {
  ModelRegistry* instance = get_instance();

  if (instance->model_registry_[name].speech_model_factory != nullptr) {
    SAFE_LOG_WARNING("speech model factory for " << name
                                                 << " already registered.");
  } else {
    instance->model_registry_[name].speech_model_factory = std::move(factory);
  }
}

SpeechModelFactory ModelRegistry::get_speech_model_factory(
    const std::string& name) {
  ModelRegistry* instance = get_instance();
  return instance->model_registry_[name].speech_model_factory;
}

ModelArgsLoader ModelRegistry::get_model_args_loader(const std::string& name) {
  const auto& registry = get_instance()->model_registry_;
  const auto it = registry.find(name);
  return it == registry.end() ? nullptr : it->second.model_args_loader;
}

TokenizerArgsLoader ModelRegistry::get_tokenizer_args_loader(
    const std::string& name) {
  ModelRegistry* instance = get_instance();

  return instance->model_registry_[name].tokenizer_args_loader;
}

void ModelRegistry::register_graph_kv_capacity(const std::string& name,
                                               GraphKVCapacityAdapter adapter) {
  get_instance()->model_registry_[name].graph_kv_capacity_adapter =
      std::move(adapter);
}

int64_t ModelRegistry::get_graph_kv_capacity(const std::string& name,
                                             const ModelArgs& args,
                                             int64_t default_capacity) {
  const auto& registry = get_instance()->model_registry_;
  const auto it = registry.find(name);
  if (it == registry.end() || !it->second.graph_kv_capacity_adapter) {
    return default_capacity;
  }
  return it->second.graph_kv_capacity_adapter(args);
}

std::unique_ptr<MultimodalProcessorBase> create_multimodal_processor(
    const std::string& model_path,
    const ModelArgs& model_args,
    std::shared_ptr<Tokenizer> tokenizer,
    int64_t max_cache_items,
    const TokenizerArgs& tokenizer_args,
    int32_t max_sequence_length,
    const std::string& extension_impl,
    const std::string& model_impl) {
  const std::string& model_type = model_args.model_type();
  std::string resolved_name;
  std::string error_message;
  CHECK(resolve_model_registration_name(
      model_type, &resolved_name, &error_message))
      << error_message;

  if (!model_args.supports_multimodal()) {
    return std::make_unique<MultimodalProcessor<TextPromptProcessor>>(
        model_args,
        std::move(tokenizer),
        tokenizer_args,
        max_sequence_length,
        model_path);
  }
  MultimodalProcessorFactory multimodal_processor_factory =
      ModelRegistry::get_multimodal_processor_factory(
          resolved_name, extension_impl, model_impl);
  CHECK(multimodal_processor_factory != nullptr)
      << "Missing multimodal processor for model type: " << model_type;
  std::unique_ptr<MultimodalProcessorBase> processor =
      multimodal_processor_factory(model_path,
                                   model_args,
                                   std::move(tokenizer),
                                   tokenizer_args,
                                   max_sequence_length);
  if (max_cache_items == 0) {
    return processor;
  }
  return std::make_unique<CacheableMultimodalProcessor>(std::move(processor),
                                                        max_cache_items);
}

std::unique_ptr<CausalLM> create_llm_model(const ModelContext& context) {
  if (!validate_implementation_selection(context)) {
    return nullptr;
  }
  const auto& args = context.get_model_args();
  const bool multimodal = args.supports_multimodal();
  const std::string& model_type = args.model_type();
  const std::string& model_impl = context.get_model_impl();
  const std::string& extension_impl = context.get_extension_impl();
  const bool is_python = ModelConfig::is_python_model_impl(model_impl);
  const bool use_extension =
      !extension_impl.empty() &&
      ModelRegistry::has_causal_extension(extension_impl, multimodal);
  if (use_extension && is_python) {
    LOG(ERROR) << "Native model extensions require model_impl=native";
    return nullptr;
  }

  std::string resolved_name;
  std::string error_message;
  if (use_extension || is_python) {
    resolved_name = canonical_model_registration_name(model_type);
  } else if (!resolve_model_registration_name(
                 model_type, &resolved_name, &error_message)) {
    LOG(ERROR) << error_message;
    return nullptr;
  }

  auto factory = ModelRegistry::get_causal_factory(
      resolved_name, use_extension ? extension_impl : model_impl, multimodal);
  if (factory) {
    return factory(context);
  }
  if (use_extension) {
    LOG(ERROR) << "Missing causal_lm extension for model type: "
               << resolved_name << " with extension_impl=" << extension_impl;
    return nullptr;
  }

  if (is_python) {
    if (multimodal) {
      if (is_glm5_next_target_model_type(model_type)) {
        resolved_name = "glm5_next_vl";
      }
      return std::make_unique<PyCausalLM>(context, std::move(resolved_name));
    }
#if defined(USE_CUDA) || defined(USE_NPU)
    return std::make_unique<PyCausalLM>(context);
#else
    LOG(ERROR) << "--model_impl=python is only supported on CUDA/NPU builds.";
    return nullptr;
#endif
  }

  LOG(ERROR) << "Unsupported model type: " << model_type
             << " for model_impl=" << canonical_model_impl(model_impl);
  return nullptr;
}

}  // namespace xllm
