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

#include "models/model_registry.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "core/common/extension_registry.h"
#include "core/common/options.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/dit_request_params.h"
#include "core/util/json_reader.h"
#include "core/util/scope_guard.h"
#include "models/dit/dit_model_policy.h"

namespace xllm {
namespace {

CausalLMFactory unused_lm_factory() {
  return [](const ModelContext& /*context*/) -> std::unique_ptr<CausalLM> {
    return nullptr;
  };
}

CausalVLMFactory unused_vlm_factory() {
  return [](const ModelContext& /*context*/) -> std::unique_ptr<CausalVLM> {
    return nullptr;
  };
}

TEST(ModelRegistryTest, PythonModelMetadataRetainsBackendDiscovery) {
  EXPECT_EQ(ModelRegistry::get_model_backend("deepseek_v32"), "llm");
  EXPECT_EQ(ModelRegistry::get_model_backend("glm_moe_dsa"), "llm");
  EXPECT_EQ(ModelRegistry::get_model_backend("glm4v"), "vlm");
  EXPECT_EQ(ModelRegistry::get_model_backend("kimi_k25"), "vlm");
}

TEST(ModelRegistryTest, ResolvesPythonOnlyDiTWithCustomModelId) {
  constexpr char kModelType[] = "MiniMaxH3ModularPipeline";
  EXPECT_FALSE(ModelRegistry::has_dit_model_factory(kModelType));
  EXPECT_EQ(resolve_dit_model_type(kModelType, "minimax-h3"), kModelType);
  EXPECT_EQ(resolve_dit_model_type("UnknownPipeline", "custom"), "custom");
}

TEST(ModelRegistryTest, VideoDecodePrecisionDependsOnPipelineAndDevice) {
  const auto* wan = find_dit_model_policy("WanImageToVideoPipeline");
  const auto* h3 = find_dit_model_policy("MiniMaxH3ModularPipeline");
  const auto* edit = find_dit_model_policy("QwenImageEditPipeline");
  ASSERT_NE(wan, nullptr);
  ASSERT_NE(h3, nullptr);
  ASSERT_NE(edit, nullptr);

  for (const auto* policy : {wan, h3, edit}) {
    validate_dit_vae_decode_dtype(policy, "fp32", /*is_npu=*/false);
  }
  validate_dit_vae_decode_dtype(nullptr, "fp32", /*is_npu=*/true);
  validate_dit_vae_decode_dtype(wan, "bf16", /*is_npu=*/true);
  validate_dit_vae_decode_dtype(h3, "fp16", /*is_npu=*/true);
  EXPECT_DEATH(validate_dit_vae_decode_dtype(wan, "fp16", /*is_npu=*/true),
               "requires Python MiniMax-H3");
  EXPECT_DEATH(validate_dit_vae_decode_dtype(h3, "bf16", /*is_npu=*/true),
               "requires Python Wan I2V");
  EXPECT_DEATH(validate_dit_vae_decode_dtype(h3, "fp16", /*is_npu=*/false),
               "on Ascend NPU");
  EXPECT_DEATH(validate_dit_vae_decode_dtype(edit, "bf16", /*is_npu=*/true),
               "requires Python Wan I2V");
  EXPECT_DEATH(validate_dit_vae_decode_dtype(edit, "fp16", /*is_npu=*/true),
               "requires Python MiniMax-H3");
}

TEST(ModelRegistryTest, RejectsUnsupportedVideoDecodeBeforeWorkerSetup) {
  std::string pattern =
      (std::filesystem::temp_directory_path() / "xllm_dit_XXXXXX").string();
  char* const directory = ::mkdtemp(pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::filesystem::path model_path(directory);
  ScopeGuard cleanup([&] { std::filesystem::remove_all(model_path); });
  std::ofstream(model_path / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  Options options;
  options.model_path(model_path.string()).backend("dit").model_id("minimax-h3");
  const auto resolve = [&](const std::string& impl) {
    DiTConfig::get_instance().dit_vae_decode_dtype("bf16");
    resolve_dit_request_policy(options, impl);
  };
  EXPECT_DEATH(resolve("python"), "dit_vae_decode_dtype=bf16");
  EXPECT_DEATH(resolve("native"), "dit_vae_decode_dtype=bf16");
}

TEST(ModelRegistryTest, RejectsUnsupportedVideoDecodePrecisionBeforeLoading) {
  const auto create = [](const std::string& model_type,
                         const std::string& dtype,
                         const std::string& impl) {
    DiTModelContext context(ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
                            {},
                            {},
                            torch::TensorOptions().device(torch::kCPU),
                            model_type);
    context.set_model_impl(impl);
    DiTConfig::get_instance().dit_vae_decode_dtype(dtype);
    create_dit_model(context);
  };
  EXPECT_DEATH(create("WanImageToVideoPipeline", "fp16", "python"),
               "dit_vae_decode_dtype=fp16");
  EXPECT_DEATH(create("MiniMaxH3ModularPipeline", "bf16", "python"),
               "dit_vae_decode_dtype=bf16");
  EXPECT_DEATH(create("MiniMaxH3ModularPipeline", "fp16", "python"),
               "requires Python MiniMax-H3 on Ascend NPU");
  EXPECT_DEATH(create("QwenImageEditPipeline", "bf16", "python"),
               "dit_vae_decode_dtype=bf16");
  EXPECT_DEATH(create("WanImageToVideoPipeline", "bf16", "native"),
               "dit_vae_decode_dtype=bf16");
}

TEST(ModelRegistryTest, QwenImageEditPoliciesDistinguishReferenceCounts) {
  const auto* edit = find_dit_model_policy(
      resolve_dit_model_type("QwenImageEditPipeline", "edit"));
  const auto* plus = find_dit_model_policy(
      resolve_dit_model_type("QwenImageEditPlusPipeline", "edit-plus"));
  ASSERT_NE(edit, nullptr);
  ASSERT_NE(plus, nullptr);
  EXPECT_FALSE(ModelRegistry::has_dit_model_factory("QwenImageEditPipeline"));
  EXPECT_FALSE(
      ModelRegistry::has_dit_model_factory("QwenImageEditPlusPipeline"));

  DiTRequestParams params;
  params.input_params.prompt = "Change the background";
  auto& media = params.input_params.media_sources;
  EXPECT_NE(edit->validate_request(params), nullptr);
  EXPECT_NE(plus->validate_request(params), nullptr);
  media.add("unknown", "image", torch::zeros({3, 32, 48}, torch::kUInt8));
  EXPECT_EQ(edit->validate_request(params), nullptr);
  EXPECT_EQ(plus->validate_request(params), nullptr);
  media.add("second", "image", torch::zeros({3, 64, 80}, torch::kUInt8));
  EXPECT_NE(edit->validate_request(params), nullptr);
  EXPECT_EQ(plus->validate_request(params), nullptr);
  media.add("clip", "video", torch::zeros({1, 3, 32, 32}, torch::kUInt8));
  EXPECT_NE(plus->validate_request(params), nullptr);
}

TEST(ModelRegistryTest, QwenImageEditValidatesPackedLatentsBeforeBatching) {
  const auto* policy = find_dit_model_policy("QwenImageEditPlusPipeline");
  ASSERT_NE(policy, nullptr);
  DiTRequestParams params;
  params.input_params.media_sources.add(
      "image", "image", torch::zeros({3, 64, 64}, torch::kUInt8));
  auto& tensors = params.input_params.tensor_sources;
  tensors.add("prompt_embed", torch::zeros({5, 3584}));
  tensors.add("latent", torch::zeros({24, 64}));
  params.generation_params.width = 96;
  params.generation_params.height = 64;
  EXPECT_EQ(policy->validate_request(params), nullptr);
  params.generation_params.height = 65;
  EXPECT_NE(policy->validate_request(params), nullptr);
  params.generation_params.height = 80;
  EXPECT_NE(policy->validate_request(params), nullptr);
  params.generation_params.height = 64;
  tensors.add("negative_prompt_embed", torch::zeros({6, 512}));
  EXPECT_NE(policy->validate_request(params), nullptr);
}

TEST(ModelRegistryTest, WanI2VRequiresOneLatentRowPerVaeRank) {
  std::string pattern =
      (std::filesystem::temp_directory_path() / "wan_XXXXXX").string();
  char* const directory = ::mkdtemp(pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::filesystem::path model_path(directory);
  ScopeGuard cleanup([&] { std::filesystem::remove_all(model_path); });
  std::ofstream(model_path / "model_index.json")
      << R"({"_class_name":"WanImageToVideoPipeline"})";
  Options options;
  options.model_path(model_path.string())
      .backend("dit")
      .model_id("wan-i2v")
      .sp_size(4);
  const auto parallel =
      resolve_dit_request_policy(options.vae_size(4), "python");
  const auto single = resolve_dit_request_policy(options.vae_size(1), "python");
  ASSERT_TRUE(parallel.validator);
  ASSERT_TRUE(single.validator);

  DiTRequestParams params;
  params.request_kind = DiTRequestKind::kVideo;
  params.input_params.prompt = "A sunrise";
  params.generation_params.height = 16;
  ASSERT_NE(single.validator(params), nullptr);
  EXPECT_STREQ(parallel.validator(params), single.validator(params));
  params.input_params.media_sources.add(
      "image", "image", torch::zeros({3, 32, 32}, torch::kUInt8));
  EXPECT_EQ(single.validator(params), nullptr);
  EXPECT_STREQ(parallel.validator(params),
               "Python Wan I2V requires at least one latent row per VAE rank");
  params.generation_params.height = 32;
  EXPECT_EQ(parallel.validator(params), nullptr);
  params.generation_params.height = 48;  // Six rows can be split unevenly.
  EXPECT_EQ(parallel.validator(params), nullptr);
}

TEST(ModelRegistryTest, PythonWanResolvesAliasAndTransformerDtype) {
  constexpr char kModelType[] = "WanImageToVideoPipeline";
  EXPECT_FALSE(ModelRegistry::has_dit_model_factory(kModelType));
  EXPECT_EQ(resolve_dit_model_type(kModelType, "wan-i2v"), kModelType);

  auto loader = ModelRegistry::get_model_args_loader("WanTransformer3DModel");
  ASSERT_NE(loader, nullptr);
  JsonReader config;
  ModelArgs args;
  ASSERT_TRUE(config.parse_text("{}"));
  ASSERT_TRUE(loader(config, &args));
  EXPECT_EQ(args.dtype(), "bfloat16");
  ASSERT_TRUE(config.parse_text(R"({"dtype":"float16"})"));
  ASSERT_TRUE(loader(config, &args));
  EXPECT_EQ(args.dtype(), "float16");
}

TEST(ModelRegistryTest, DeepseekV4DSparkUsesTorchBackend) {
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("deepseek_v4_dspark",
                                         "AUTO",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "deepseek_v4_dspark");
  EXPECT_TRUE(error_message.empty());

  EXPECT_TRUE(resolve_model_registration("deepseek_v4_dspark",
                                         "TORCH",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "deepseek_v4_dspark");
}

TEST(ModelRegistryTest, ExtensionModelUsesTorchRouting) {
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("extension_model",
                                         "AUTO",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "extension_model");
  EXPECT_TRUE(error_message.empty());
}

TEST(ModelRegistryTest, GlmMoeDsaMtpUsesTorchBackend) {
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("glm_moe_dsa_mtp",
                                         "AUTO",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "glm_moe_dsa_mtp");
  EXPECT_TRUE(error_message.empty());

  EXPECT_TRUE(resolve_model_registration("glm_moe_dsa_mtp",
                                         "TORCH",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "glm_moe_dsa_mtp");
}

TEST(ModelRegistryTest, NpuResolutionUsesEachInstanceExtensionSelection) {
  std::string directory_pattern =
      (std::filesystem::temp_directory_path() / "xllm_extension_options_XXXXXX")
          .string();
  char* const directory = ::mkdtemp(directory_pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::filesystem::path model_path(directory);
  ScopeGuard remove_directory(
      [&model_path] { std::filesystem::remove_all(model_path); });
  {
    std::ofstream config(model_path / "config.json");
    config << R"({"model_type":"qwen2"})";
    ASSERT_TRUE(config.good());
  }

  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  KernelConfig& kernel_config = KernelConfig::get_instance();
  ModelConfig& model_config = ModelConfig::get_instance();
  const std::string previous_extension = execution_config.extension_impl();
  const std::string previous_backend = kernel_config.npu_kernel_backend();
  const std::string previous_model_impl = model_config.model_impl();
  ScopeGuard restore_config([&] {
    execution_config.extension_impl(previous_extension);
    kernel_config.npu_kernel_backend(previous_backend);
    model_config.model_impl(previous_model_impl);
  });
  execution_config.extension_impl("unrelated_process_extension");
  model_config.model_impl("");

  const std::string family = "npu_public_options_custom";
  ASSERT_TRUE(ModelRegistry::register_causallm_factory(
      "qwen2", family, unused_lm_factory()));

  Options selected_options;
  selected_options.model_path(model_path.string())
      .backend("llm")
      .extension_impl(family);
  Options builtin_options;
  builtin_options.model_path(model_path.string()).backend("llm");

  resolve_npu_kernel_backend(&selected_options,
                             /*model_component=*/"causal_lm");
  resolve_npu_kernel_backend(&builtin_options, /*model_component=*/"causal_lm");

  EXPECT_EQ(selected_options.npu_kernel_backend(), "TORCH");
  EXPECT_EQ(builtin_options.npu_kernel_backend(), "TORCH");
  EXPECT_EQ(selected_options.extension_impl(), family);
  EXPECT_TRUE(builtin_options.extension_impl().empty());
  EXPECT_EQ(execution_config.extension_impl(), "unrelated_process_extension");

  Options python_options;
  python_options.model_impl(/*value=*/"py").npu_kernel_backend(/*value=*/"ATB");
  resolve_npu_kernel_backend(&python_options, /*model_component=*/"causal_lm");
  EXPECT_EQ(python_options.npu_kernel_backend(), "TORCH");
}

TEST(ModelRegistryTest, SelectedLlmExtensionResolvesBeforeBuiltinBackendRules) {
  const std::string family = "npu_backend_lm_custom";
  ASSERT_TRUE(ModelRegistry::register_causallm_factory(
      "qwen2", family, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "AUTO",
                                         family,
                                         "causal_lm",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2");
  EXPECT_TRUE(error_message.empty());

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "TORCH",
                                         family,
                                         "causal_lm",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2");
}

TEST(ModelRegistryTest, SelectedVlmExtensionResolvesBeforeBuiltinBackendRules) {
  const std::string family = "npu_backend_vlm_custom";
  ASSERT_TRUE(ModelRegistry::register_causalvlm_factory(
      "qwen2_5_vl", family, unused_vlm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2_5_vl",
                                         "AUTO",
                                         family,
                                         "causal_vlm",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2_5_vl");

  EXPECT_TRUE(resolve_model_registration("qwen2_5_vl",
                                         "TORCH",
                                         family,
                                         "causal_vlm",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2_5_vl");
}

TEST(ModelRegistryTest, ExecutorOnlyFamilyRetainsBuiltinBackendRules) {
  const std::string family = "npu_backend_executor_custom";
  ExtensionRegistry::get_instance().register_implementation(family, "executor");
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "AUTO",
                                         family,
                                         "causal_lm",
                                         &effective_backend,
                                         &resolved_name));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2");

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "TORCH",
                                         family,
                                         "causal_lm",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_TRUE(error_message.empty());
}

TEST(ModelRegistryTest, ExtensionBackendSelectionIsSpecificToModelComponent) {
  const std::string family = "npu_backend_other_component_custom";
  ASSERT_TRUE(ModelRegistry::register_causalvlm_factory(
      "qwen2", family, unused_vlm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "TORCH",
                                         family,
                                         "causal_lm",
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_TRUE(error_message.empty());
}

TEST(ModelRegistryTest, SelectedModelFamilyRequiresRequestedType) {
  const std::string family = "npu_backend_missing_model_custom";
  ASSERT_TRUE(ModelRegistry::register_causallm_factory(
      "npu_backend_other_model", family, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_FALSE(resolve_model_registration("qwen2",
                                          "AUTO",
                                          family,
                                          "causal_lm",
                                          &effective_backend,
                                          &resolved_name,
                                          &error_message));
  EXPECT_EQ(error_message,
            "Missing causal_lm extension for model type: qwen2 with "
            "extension_impl=" +
                family);
}

TEST(ModelRegistryTest, SelectedExtensionStillValidatesBackend) {
  const std::string family = "npu_backend_validation_custom";
  ASSERT_TRUE(ModelRegistry::register_causallm_factory(
      "qwen2", family, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_FALSE(resolve_model_registration("qwen2",
                                          "INVALID",
                                          family,
                                          "causal_lm",
                                          &effective_backend,
                                          &resolved_name,
                                          &error_message));
  EXPECT_EQ(error_message,
            "Unsupported --npu_kernel_backend=INVALID. Supported values: "
            "AUTO, TORCH.");
}

TEST(ModelRegistryTest, UnknownExtensionFamilyCannotBypassBackendRules) {
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_FALSE(resolve_model_registration("qwen2",
                                          "TORCH",
                                          "npu_backend_unknown_custom",
                                          "causal_lm",
                                          &effective_backend,
                                          &resolved_name,
                                          &error_message));
  EXPECT_EQ(error_message, "Unknown extension_impl=npu_backend_unknown_custom");
}

}  // namespace
}  // namespace xllm
