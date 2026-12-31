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

#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/model/dit_model_policy.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm-omni/proto/image_generation.pb.h"
#include "xllm/core/common/options.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/util/scope_guard.h"

namespace xllm_omni {
namespace {

class DiTModelLoaderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "xllm_dit_XXXXXX").string();
    char* directory = ::mkdtemp(pattern.data());
    ASSERT_NE(directory, nullptr);
    model_path_ = directory;
  }

  void TearDown() override { std::filesystem::remove_all(model_path_); }

  std::filesystem::path model_path_;
};

TEST_F(DiTModelLoaderTest, LoadsIndexedDiffusionModelWithoutRootConfig) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "MiniMaxH3ModularPipeline",
    "_diffusers_version": "0.36.0.dev0"
  })json";

  EXPECT_TRUE(validate_dit_checkpoint(model_path_, "minimax-h3").ok());
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "MiniMaxH3ModularPipeline");
}

TEST_F(DiTModelLoaderTest, MiniMaxH3ImageResolvesModularComponents) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "MiniMaxH3ImagePipeline",
    "_diffusers_version": "0.37.0",
    "transformer": ["native", "MiniMaxH3DiTModel"]
  })json";
  std::ofstream(model_path_ / "modular_model_index.json") << R"json({
    "_class_name": "MiniMaxH3ImageModularPipeline",
    "sample_sigmas": [1.0, 0.9, 0.8, 0.7, 0.5, 0.2, 0.0],
    "transformer": ["diffusers", "MiniMaxH3ImageTransformer2DModel",
                    {"subfolder": "transformer_diffusers"}],
    "vae": ["diffusers", "AutoencoderKLMiniMaxH3Image",
            {"subfolder": "vae_diffusers"}]
  })json";
  for (const char* name : {"transformer_diffusers", "vae_diffusers"}) {
    const auto path = model_path_ / name;
    std::filesystem::create_directory(path);
    std::ofstream(path / "config.json") << "{}";
    std::ofstream(path / "model.safetensors");
  }

  EXPECT_TRUE(validate_dit_checkpoint(model_path_, "art").ok());
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "MiniMaxH3ImagePipeline");
  EXPECT_EQ(loader.get_torch_dtype(), "bfloat16");
  EXPECT_FALSE(loader.has_component("sample_sigmas"));
  ASSERT_TRUE(loader.has_component("transformer"));
  ASSERT_TRUE(loader.has_component("vae"));
  EXPECT_EQ(loader.take_component_loader("transformer")->model_weights_path(),
            (model_path_ / "transformer_diffusers").string());
  EXPECT_EQ(loader.take_component_loader("vae")->model_weights_path(),
            (model_path_ / "vae_diffusers").string());
}

TEST_F(DiTModelLoaderTest, MiniMaxH3ImageAliasSelectsImageRequestPolicy) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ImagePipeline"})";
  std::ofstream(model_path_ / "modular_model_index.json")
      << R"({"_class_name":"MiniMaxH3ImageModularPipeline"})";
  xllm::Options options;
  options.model_path(model_path_.string()).model_id("art").model_impl("python");
  const auto policy = resolve_dit_request_policy(options);
  ASSERT_TRUE(policy.validator);
  EXPECT_FALSE(policy.video_request_policy.has_value());

  xllm::proto::ImageGenerationRequest image;
  image.set_model("art");
  image.mutable_input()->set_prompt("A paper boat");
  DiTRequestParams request(image,
                           /*x_rid=*/"rid",
                           /*x_rtime=*/"rtime",
                           /*request_payload=*/{},
                           policy.image_defaults);
  ASSERT_TRUE(request.validate().ok());
  EXPECT_EQ(request.generation_params.width, 2048);
  EXPECT_EQ(request.generation_params.height, 2048);
  EXPECT_EQ(policy.validate(request), nullptr);
  auto& media = request.input_params.media_sources;
  media.add("first", "image", torch::zeros({3, 64, 64}, torch::kUInt8));
  media.add("second", "image", torch::zeros({3, 48, 32}, torch::kUInt8));
  EXPECT_EQ(policy.validate(request), nullptr);
  auto& execution = xllm::ExecutionConfig::get_instance();
  const bool saved_shm = execution.enable_shm();
  const uint64_t saved_size = execution.output_shm_size();
  xllm::ScopeGuard restore(
      [&] { execution.enable_shm(saved_shm).output_shm_size(saved_size); });
  execution.enable_shm(true).output_shm_size(128);
  request.generation_params.width = 4096;
  request.generation_params.height = 4096;
  EXPECT_NE(policy.validate(request), nullptr);
  execution.output_shm_size(256);
  EXPECT_EQ(policy.validate(request), nullptr);

  request.generation_params.num_inference_steps = 7;
  EXPECT_NE(policy.validate(request), nullptr);
  request.generation_params = policy.image_defaults;
  media.add("clip", "video", torch::zeros({1, 3, 64, 64}, torch::kUInt8));
  EXPECT_NE(policy.validate(request), nullptr);
}

TEST_F(DiTModelLoaderTest, MiniMaxH3ImageRequiresMatchingModularIndex) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ImagePipeline"})";
  EXPECT_EQ(validate_dit_checkpoint(model_path_, "art").code(),
            xllm::StatusCode::NOT_FOUND);
  std::ofstream(model_path_ / "modular_model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  EXPECT_EQ(validate_dit_checkpoint(model_path_, "art").code(),
            xllm::StatusCode::INVALID_ARGUMENT);
}

TEST_F(DiTModelLoaderTest, DetectsRegisteredPipelineWithoutVersion) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"FluxPipeline"})";
  EXPECT_TRUE(validate_dit_checkpoint(model_path_, "custom-name").ok());
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "FluxPipeline");
}

TEST_F(DiTModelLoaderTest,
       DetectsAndLoadsModularIndexWhenStandardIndexIsAbsent) {
  std::ofstream(model_path_ / "modular_model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  EXPECT_TRUE(validate_dit_checkpoint(model_path_, "minimax-h3").ok());
  DiTModelLoader modular(model_path_.string());
  EXPECT_EQ(modular.get_model_type(), "MiniMaxH3ModularPipeline");

  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"WanImageToVideoPipeline"})";
  EXPECT_TRUE(validate_dit_checkpoint(model_path_, "wan").ok());
  DiTModelLoader standard(model_path_.string());
  EXPECT_EQ(standard.get_model_type(), "WanImageToVideoPipeline");
}

TEST_F(DiTModelLoaderTest, RequiresIndexEvenForRegisteredModelIds) {
  std::ofstream(model_path_ / "config.json") << R"({"model_type":"qwen3"})";
  EXPECT_EQ(validate_dit_checkpoint(model_path_, "FluxPipeline").code(),
            xllm::StatusCode::NOT_FOUND);
}

TEST_F(DiTModelLoaderTest, RejectsInvalidOrUnsupportedDiffusionIndexes) {
  const auto path = model_path_ / "model_index.json";
  std::ofstream(path) << "{";
  EXPECT_EQ(validate_dit_checkpoint(model_path_, "broken").code(),
            xllm::StatusCode::INVALID_ARGUMENT);
  std::ofstream(path) << R"({"_class_name":42})";
  EXPECT_EQ(validate_dit_checkpoint(model_path_, "broken").code(),
            xllm::StatusCode::INVALID_ARGUMENT);
  std::ofstream(path)
      << R"({"_class_name":"CustomPipeline","_diffusers_version":"0.36.0"})";
  const auto status = validate_dit_checkpoint(model_path_, "custom");
  EXPECT_EQ(status.code(), xllm::StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("CustomPipeline"), std::string::npos);
  EXPECT_NE(status.message().find("Flux2KleinPipeline"), std::string::npos);
  RecordProperty("checkpoint_error", status.message());
  EXPECT_TRUE(validate_dit_checkpoint(model_path_, "FluxPipeline").ok());
}

TEST_F(DiTModelLoaderTest, RejectsUnsupportedOptionsBeforeWorkerSetup) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"Flux2KleinPipeline"})";
  xllm::Options options;
  options.model_path(model_path_.string())
      .model_id("FluxPipeline")
      .model_impl("python");
  ASSERT_TRUE(resolve_dit_request_policy(options).validator);
  auto& config = DiTConfig::get_instance();
  EXPECT_DEATH(
      {
        config.enable_cache_dit(true);
        resolve_dit_request_policy(options);
      },
      "Cache-DiT requires .*FluxPipeline");
  EXPECT_DEATH(
      {
        config.dit_online_quantization("w8a8_dynamic");
        resolve_dit_request_policy(options);
      },
      "w8a8_dynamic requires .*MiniMaxH3ModularPipeline, "
      "WanImageToVideoPipeline");
  EXPECT_DEATH(
      {
        config.dit_minimax_h3_rainfusion_enabled(true);
        resolve_dit_request_policy(options);
      },
      "RainFusion requires Python MiniMax-H3");
  EXPECT_DEATH(
      {
        config.dit_minimax_h3_vae_decoder_partition(true);
        resolve_dit_request_policy(options);
      },
      "dit_minimax_h3_vae_decoder_partition requires Python MiniMax-H3");
}

#if defined(USE_NPU)
TEST_F(DiTModelLoaderTest, QwenImageEditLoadsTransformerDtype) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "QwenImageEditPlusPipeline",
    "transformer": ["diffusers", "QwenImageTransformer2DModel"]
  })json";
  const auto transformer = model_path_ / "transformer";
  std::filesystem::create_directory(transformer);
  std::ofstream(transformer / "model.safetensors");
  std::ofstream(transformer / "config.json") << "{}";
  EXPECT_EQ(DiTModelLoader(model_path_.string()).get_torch_dtype(), "bfloat16");

  std::ofstream(transformer / "config.json") << R"({"dtype":"float16"})";
  EXPECT_EQ(DiTModelLoader(model_path_.string()).get_torch_dtype(), "float16");
}
#endif

TEST_F(DiTModelLoaderTest, QwenImageEditUsesProcessorTokenizer) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "QwenImageEditPipeline",
    "tokenizer": ["transformers", "Qwen2Tokenizer"],
    "processor": ["transformers", "Qwen2VLProcessor"]
  })json";
  const auto tokenizer = model_path_ / "tokenizer";
  const auto processor = model_path_ / "processor";
  std::filesystem::create_directory(tokenizer);
  std::filesystem::create_directory(processor);
  std::ofstream(tokenizer / "tokenizer_config.json") << "{}";
  std::ofstream(processor / "tokenizer_config.json") << "{}";
  std::ofstream(processor / "tokenizer.json") << "{}";

  DiTModelLoader loader(model_path_.string());
  auto component = loader.take_component_loader("tokenizer");
  EXPECT_EQ(component->tokenizer_args().vocab_file(),
            (processor / "tokenizer.json").string());

  std::ofstream(tokenizer / "tokenizer.json") << "{}";
  DiTModelLoader with_tokenizer(model_path_.string());
  component = with_tokenizer.take_component_loader("tokenizer");
  EXPECT_EQ(component->tokenizer_args().vocab_file(),
            (tokenizer / "tokenizer.json").string());
}

TEST_F(DiTModelLoaderTest, WanTransformerDeterminesPipelinePrecision) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "WanImageToVideoPipeline",
    "transformer": ["diffusers", "WanTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"]
  })json";
  for (const auto* name : {"transformer", "vae"}) {
    std::filesystem::create_directory(model_path_ / name);
    std::ofstream(model_path_ / name / "model.safetensors");
    std::ofstream(model_path_ / name / "config.json") << "{}";
  }
  std::ofstream(model_path_ / "vae" / "config.json")
      << R"({"dtype":"float32"})";
  EXPECT_EQ(DiTModelLoader(model_path_.string()).get_torch_dtype(), "bfloat16");
  std::ofstream(model_path_ / "transformer" / "config.json")
      << R"({"dtype":"float16"})";
  EXPECT_EQ(DiTModelLoader(model_path_.string()).get_torch_dtype(), "float16");
}

TEST(DiTModelPolicyTest, ResolvesPythonOnlyDiTWithCustomModelId) {
  constexpr char kModelType[] = "MiniMaxH3ModularPipeline";
  EXPECT_NE(find_dit_model_policy(kModelType), nullptr);
  EXPECT_EQ(resolve_dit_model_type(kModelType, "minimax-h3"), kModelType);
  EXPECT_EQ(resolve_dit_model_type("UnknownPipeline", "custom"), "custom");
}

TEST(DiTModelPolicyTest, VideoDecodePrecisionDependsOnPipelineAndDevice) {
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

TEST(DiTModelPolicyTest, RejectsUnsupportedVideoDecodeBeforeWorkerSetup) {
  std::string pattern =
      (std::filesystem::temp_directory_path() / "xllm_dit_XXXXXX").string();
  char* const directory = ::mkdtemp(pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::filesystem::path model_path(directory);
  xllm::ScopeGuard cleanup([&] { std::filesystem::remove_all(model_path); });
  std::ofstream(model_path / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  xllm::Options options;
  options.model_path(model_path.string()).model_id("minimax-h3");
  const auto resolve = [&](const std::string& impl) {
    DiTConfig::get_instance().dit_vae_decode_dtype("bf16");
    options.model_impl(impl);
    resolve_dit_request_policy(options);
  };
  EXPECT_DEATH(resolve("python"), "dit_vae_decode_dtype=bf16");
  EXPECT_DEATH(resolve("native"), "dit_vae_decode_dtype=bf16");
}

TEST_F(DiTModelLoaderTest,
       RejectsUnsupportedVideoDecodePrecisionBeforeLoading) {
  std::ofstream(model_path_ / "model_index.json") << "{}";
  DiTModelLoader loader(model_path_.string());
  const DiTParallelArgs parallel;
  const auto create = [&](const std::string& model_type,
                          const std::string& dtype,
                          const std::string& impl) {
    const DiTModelContext context{parallel,
                                  loader,
                                  torch::TensorOptions().device(torch::kCPU),
                                  model_type,
                                  impl};
    DiTConfig::get_instance().dit_vae_decode_dtype(dtype);
    resolve_dit_model_policy(context);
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

TEST(DiTModelPolicyTest,
     QwenImageEditPoliciesDistinguishOverlapAndReferenceCounts) {
  const auto* edit = find_dit_model_policy(
      resolve_dit_model_type("QwenImageEditPipeline", "edit"));
  const auto* plus = find_dit_model_policy(
      resolve_dit_model_type("QwenImageEditPlusPipeline", "edit-plus"));
  ASSERT_NE(edit, nullptr);
  ASSERT_NE(plus, nullptr);
  EXPECT_FALSE(edit->sp_communication_overlap);
  EXPECT_TRUE(plus->sp_communication_overlap);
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

TEST(DiTModelPolicyTest, QwenImageEditValidatesPackedLatentsBeforeBatching) {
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

TEST(DiTModelPolicyTest, WanI2VRequiresOneLatentRowPerVaeRank) {
  std::string pattern =
      (std::filesystem::temp_directory_path() / "wan_XXXXXX").string();
  char* const directory = ::mkdtemp(pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::filesystem::path model_path(directory);
  xllm::ScopeGuard cleanup([&] { std::filesystem::remove_all(model_path); });
  std::ofstream(model_path / "model_index.json")
      << R"({"_class_name":"WanImageToVideoPipeline"})";
  xllm::Options options;
  options.model_path(model_path.string()).model_id("wan-i2v");
  auto& config = DiTConfig::get_instance();
  const int32_t saved = config.vae_size();
  xllm::ScopeGuard restore([&] { config.vae_size(saved); });
  config.vae_size(4);
  options.model_impl("python");
  const auto parallel = resolve_dit_request_policy(options);
  config.vae_size(1);
  const auto single = resolve_dit_request_policy(options);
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

TEST(DiTModelPolicyTest, PythonWanResolvesAlias) {
  constexpr char kModelType[] = "WanImageToVideoPipeline";
  EXPECT_NE(find_dit_model_policy(kModelType), nullptr);
  EXPECT_EQ(resolve_dit_model_type(kModelType, "wan-i2v"), kModelType);
}

}  // namespace
}  // namespace xllm_omni
