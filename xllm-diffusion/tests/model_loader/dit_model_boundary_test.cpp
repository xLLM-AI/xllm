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

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "core/framework/config/config_utils.h"
#include "core/framework/config/help_formatter.h"
#include "core/framework/model_loader/model_loader.h"
#include "models/model_registry.h"
#include "xllm-diffusion/config/dit_config.h"
#include "xllm-diffusion/model_context/dit_model_context.h"
#include "xllm-diffusion/model_loader/dit_model_loader.h"
#include "xllm-diffusion/models/dit_model_registry.h"

#if defined(USE_NPU)
#include "xllm-diffusion/models/transformers/transformer_wan.h"
#endif

namespace xllm {
namespace {

template <typename Args>
concept HasVaeArgs = requires(Args args) { args.vae_args(); };

static_assert(!HasVaeArgs<ModelArgs>);
static_assert(HasVaeArgs<DiTModelArgs>);

class DiTModelBoundaryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string directory_template =
        (std::filesystem::temp_directory_path() / "xllm_dit_boundary_XXXXXX")
            .string();
    ASSERT_NE(mkdtemp(directory_template.data()), nullptr);
    model_path_ = directory_template;
  }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(model_path_, error);
    EXPECT_FALSE(error) << error.message();
  }

  void write_config(const std::string& json) {
    std::ofstream(model_path_ / "config.json") << json;
  }

  std::filesystem::path model_path_;
};

TEST_F(DiTModelBoundaryTest, LoadsIndexedDiffusionModelWithoutRootConfig) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "MiniMaxH3ModularPipeline",
    "_diffusers_version": "0.36.0.dev0"
  })json";

  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "MiniMaxH3ModularPipeline");
}

#if defined(USE_NPU)
TEST_F(DiTModelBoundaryTest, LoadsNativeWanSchemaAndCreatesSharedLayerContext) {
  write_config(R"({"dtype":"float32","num_attention_heads":4,
                   "attention_head_dim":16,"in_channels":8,
                   "patch_size":[1,2,2],"ffn_dim":128})");
  DiTFolderLoader loader(
      model_path_.string(), "transformer", "WanTransformer3DModel");

  EXPECT_EQ(loader.model_args().n_heads(), 4);
  EXPECT_EQ(loader.model_args().head_dim(), 16);
  EXPECT_EQ(loader.model_args().dit_in_channels(), 8);
  EXPECT_EQ(loader.model_args().wan_patch_size(),
            (std::vector<int64_t>{1, 2, 2}));
  EXPECT_EQ(ModelRegistry::get_model_args_loader("WanTransformer3DModel"),
            nullptr);

  const DiTModelContext pipeline_context(
      ParallelArgs(0, 1, nullptr),
      {{"transformer", loader.model_args()}},
      {{"transformer", loader.quant_args()}},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU),
      "WanImageToVideoPipeline");
  const auto component = pipeline_context.get_component_context("transformer");
  EXPECT_EQ(component.get_model_args().dit_in_channels(), 8);
  EXPECT_EQ(component.layer_context().get_model_args().n_heads(), 4);
  EXPECT_EQ(component.layer_context().get_model_args().dtype(), "float32");
  EXPECT_EQ(component.layer_context().get_tensor_options().device(),
            torch::Device(torch::kCPU));
}

#endif

TEST_F(DiTModelBoundaryTest, KeepsLanguageAndDiffusionArgumentSchemasSeparate) {
  const std::string model_type = "boundary_separate_schemas";
  ModelRegistry::register_model_args_loader(
      model_type, [](const JsonReader&, ModelArgs* args) {
        args->hidden_size(99);
        return true;
      });
  DiTModelRegistry::register_model_args_loader(
      model_type, [](const JsonReader& json, DiTModelArgs* args) {
        LOAD_ARG(dit_in_channels, "in_channels");
        LOAD_ARG(hidden_size, "hidden_size");
        return true;
      });
  write_config(R"({"in_channels":8,"hidden_size":64})");

  DiTFolderLoader loader(model_path_.string(), "transformer", model_type);
  EXPECT_EQ(loader.model_args().dit_in_channels(), 8);
  EXPECT_EQ(loader.model_args().hidden_size(), 64);

  JsonReader json;
  ASSERT_TRUE(json.parse((model_path_ / "config.json").string()));
  ModelArgs language_args;
  ASSERT_TRUE(
      ModelRegistry::get_model_args_loader(model_type)(json, &language_args));
  EXPECT_EQ(language_args.hidden_size(), 99);
}

TEST_F(DiTModelBoundaryTest, AdaptsSharedEncoderLoaderAtExplicitBoundary) {
  const std::string model_type = "boundary_shared_encoder";
  ModelRegistry::register_model_args_loader(
      model_type, [](const JsonReader& json, ModelArgs* args) {
        LOAD_ARG(hidden_size, "hidden_size");
        LOAD_ARG(dtype, "dtype");
        return true;
      });
  write_config(R"({"hidden_size":32,"dtype":"float32"})");

  auto component = std::make_unique<DiTFolderLoader>(
      model_path_.string(), "text_encoder", model_type);
  EXPECT_EQ(component->model_args().hidden_size(), 32);
  auto shared_loader = make_layer_model_loader(std::move(component));

  EXPECT_EQ(shared_loader->model_args().hidden_size(), 32);
  EXPECT_EQ(shared_loader->model_args().dtype(), "float32");
  EXPECT_EQ(shared_loader->model_weights_path(), model_path_.string());
  EXPECT_TRUE(shared_loader->get_state_dicts().empty());
}

TEST(DiTModelRegistryTest, PreservesSchemaRegistrationAcrossHeaderInclusions) {
  const std::string model_type = "boundary_repeated_schema";
  DiTModelRegistry::register_model_args_loader(
      model_type, [](const JsonReader&, DiTModelArgs* args) {
        args->dit_in_channels(8);
        return true;
      });
  DiTModelRegistry::register_model_args_loader(
      model_type, [](const JsonReader&, DiTModelArgs* args) {
        args->dit_in_channels(16);
        return true;
      });

  DiTModelArgs args;
  ASSERT_TRUE(
      DiTModelRegistry::get_model_args_loader(model_type)(JsonReader{}, &args));
  EXPECT_EQ(args.dit_in_channels(), 8);
}

TEST(DiTApplicationBoundaryTest, AddsGenerationOptionsOnlyToApplicationHelp) {
  EXPECT_EQ(HelpFormatter::generate_help().find("--dit_h3_task_type"),
            std::string::npos);
  EXPECT_NE(HelpFormatter::generate_help({DiTConfig::option_category()})
                .find("--dit_h3_task_type"),
            std::string::npos);
}

TEST_F(DiTModelBoundaryTest, AddsGenerationConfigOnlyToApplicationDump) {
  const google::FlagSaver flags;
  const std::string output_path = (model_path_ / "startup.json").string();
  google::SetCommandLineOption("enable_dump_config_json", "true");
  google::SetCommandLineOption("dump_config_json_file", output_path.c_str());

  auto& dit_config = DiTConfig::get_instance();
  const int32_t original_batch_size = dit_config.max_requests_per_batch();
  dit_config.max_requests_per_batch(3);
  config::dump_startup_config([](nlohmann::ordered_json& json) {
    DiTConfig::get_instance().append_config_json(json);
  });
  dit_config.max_requests_per_batch(original_batch_size);

  JsonReader application_dump;
  ASSERT_TRUE(application_dump.parse(output_path));
  EXPECT_EQ(application_dump.value<int32_t>("max_requests_per_batch"), 3);

  config::dump_startup_config();
  JsonReader common_dump;
  ASSERT_TRUE(common_dump.parse(output_path));
  EXPECT_FALSE(common_dump.contains("max_requests_per_batch"));
}

}  // namespace
}  // namespace xllm
