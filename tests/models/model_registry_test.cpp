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
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/util/json_reader.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

CausalLMFactory unused_lm_factory() {
  return [](const ModelContext& /*context*/) -> std::unique_ptr<CausalLM> {
    return nullptr;
  };
}

TEST(ModelRegistryTest, PythonModelsExposeLoadersAndImageProcessors) {
  for (const char* name :
       {"deepseek_v32", "glm_moe_dsa", "glm4v", "kimi_k25"}) {
    SCOPED_TRACE(name);
    EXPECT_NE(ModelRegistry::get_model_args_loader(name), nullptr);
  }
  EXPECT_EQ(ModelRegistry::get_multimodal_processor_factory("deepseek_v32"),
            nullptr);
  EXPECT_EQ(ModelRegistry::get_multimodal_processor_factory("glm_moe_dsa"),
            nullptr);
  EXPECT_NE(ModelRegistry::get_multimodal_processor_factory("glm4v"), nullptr);
  EXPECT_NE(ModelRegistry::get_multimodal_processor_factory("kimi_k25"),
            nullptr);
}

TEST(ModelRegistryTest, Qwen25VLOnlyReplacesMaskedEmbeddingRows) {
  const auto factory = ModelRegistry::get_causal_factory(
      "qwen2_5_vl", "native", /*multimodal=*/true);
  ASSERT_TRUE(factory);

  ProcessGroup group(/*rank=*/0, /*world_size=*/1, torch::Device(torch::kCPU));
  ParallelArgs parallel(/*rank=*/0, /*world_size=*/1, &group);
  parallel.tp_group_ = &group;
  ModelArgs args;
  args.model_type("qwen2_5_vl");
  args.supports_multimodal(true);
  args.embedding_mode(true);
  args.hidden_size(4);
  args.n_heads(1);
  args.n_layers(0);
  args.vocab_size(8);
  args.mm_num_channels(3);
  args.mm_hidden_size(4);
  args.mm_head_dim(4);
  args.mm_projection_dim(4);
  args.mm_patch_size(2);
  args.mm_temporal_patch_size(1);
  args.mm_spatial_merge_size(2);
  args.mm_image_merge_size(2);
  ModelContext context(
      parallel,
      args,
      QuantArgs(),
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
  context.set_enable_return_mm_full_embeddings(true);
  auto model = factory(context);
  model->get_word_embedding()->weight().fill_(1.0f);

  ModelParams params(/*is_multimodal=*/true);
  const auto tokens = torch::tensor({1, 2, 3}, torch::kLong);
  const auto image = torch::full({1, 4}, 2.0f);
  const auto video = torch::full({1, 4}, 3.0f);
  params.multimodal->mm_data = MMBatchData(MMType::IMAGE | MMType::VIDEO,
                                           {{"image|embedding", image},
                                            {"image|mask", tokens == 2},
                                            {"video|embedding", video},
                                            {"video|mask", tokens == 3}});
  const auto merged = model->get_input_embeddings(tokens, params);
  EXPECT_TRUE(
      torch::equal(merged, torch::cat({torch::ones({1, 4}), image, video})));
  EXPECT_TRUE(torch::equal(
      model->pooler(merged, torch::tensor({2}, torch::kLong)), merged));

  ModelParams text(/*is_multimodal=*/true);
  EXPECT_TRUE(torch::equal(model->get_input_embeddings(tokens, text),
                           torch::ones({3, 4})));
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
  ASSERT_TRUE(ModelRegistry::register_causal_factory(
      "qwen2", family, /*multimodal=*/false, unused_lm_factory()));

  Options selected_options;
  selected_options.model_path(model_path.string()).extension_impl(family);
  Options builtin_options;
  builtin_options.model_path(model_path.string());

  resolve_npu_kernel_backend(&selected_options);
  resolve_npu_kernel_backend(&builtin_options);

  EXPECT_EQ(selected_options.npu_kernel_backend(), "TORCH");
  EXPECT_EQ(builtin_options.npu_kernel_backend(), "TORCH");
  EXPECT_EQ(selected_options.extension_impl(), family);
  EXPECT_TRUE(builtin_options.extension_impl().empty());
  EXPECT_EQ(execution_config.extension_impl(), "unrelated_process_extension");

  Options python_options;
  python_options.model_impl(/*value=*/"py").npu_kernel_backend(/*value=*/"ATB");
  resolve_npu_kernel_backend(&python_options);
  EXPECT_EQ(python_options.npu_kernel_backend(), "TORCH");
}

TEST(ModelRegistryTest, SelectedLlmExtensionResolvesBeforeBuiltinBackendRules) {
  const std::string family = "npu_backend_lm_custom";
  ASSERT_TRUE(ModelRegistry::register_causal_factory(
      "qwen2", family, /*multimodal=*/false, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "AUTO",
                                         family,
                                         /*multimodal=*/false,
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2");
  EXPECT_TRUE(error_message.empty());

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "TORCH",
                                         family,
                                         /*multimodal=*/false,
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2");
}

TEST(ModelRegistryTest, SelectedVlmExtensionResolvesBeforeBuiltinBackendRules) {
  const std::string family = "npu_backend_vlm_custom";
  ASSERT_TRUE(ModelRegistry::register_causal_factory(
      "qwen2_5_vl", family, /*multimodal=*/true, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2_5_vl",
                                         "AUTO",
                                         family,
                                         /*multimodal=*/true,
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2_5_vl");

  EXPECT_TRUE(resolve_model_registration("qwen2_5_vl",
                                         "TORCH",
                                         family,
                                         /*multimodal=*/true,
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
                                         /*multimodal=*/false,
                                         &effective_backend,
                                         &resolved_name));
  EXPECT_EQ(effective_backend, "TORCH");
  EXPECT_EQ(resolved_name, "qwen2");

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "TORCH",
                                         family,
                                         /*multimodal=*/false,
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_TRUE(error_message.empty());
}

TEST(ModelRegistryTest, ExtensionBackendSelectionIsSpecificToLoadingMode) {
  const std::string family = "npu_backend_multimodal_only";
  ASSERT_TRUE(ModelRegistry::register_causal_factory(
      "qwen2", family, /*multimodal=*/true, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_TRUE(resolve_model_registration("qwen2",
                                         "TORCH",
                                         family,
                                         /*multimodal=*/false,
                                         &effective_backend,
                                         &resolved_name,
                                         &error_message));
  EXPECT_TRUE(error_message.empty());
}

TEST(ModelRegistryTest, SelectedModelFamilyRequiresRequestedType) {
  const std::string family = "npu_backend_missing_model_custom";
  ASSERT_TRUE(ModelRegistry::register_causal_factory("npu_backend_other_model",
                                                     family,
                                                     /*multimodal=*/false,
                                                     unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_FALSE(resolve_model_registration("qwen2",
                                          "AUTO",
                                          family,
                                          /*multimodal=*/false,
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
  ASSERT_TRUE(ModelRegistry::register_causal_factory(
      "qwen2", family, /*multimodal=*/false, unused_lm_factory()));
  std::string effective_backend;
  std::string resolved_name;
  std::string error_message;

  EXPECT_FALSE(resolve_model_registration("qwen2",
                                          "INVALID",
                                          family,
                                          /*multimodal=*/false,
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
                                          /*multimodal=*/false,
                                          &effective_backend,
                                          &resolved_name,
                                          &error_message));
  EXPECT_EQ(error_message, "Unknown extension_impl=npu_backend_unknown_custom");
}

}  // namespace
}  // namespace xllm
