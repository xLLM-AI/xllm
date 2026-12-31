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

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <variant>
#include <vector>

#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm-omni/proto/image_generation.pb.h"
#include "xllm/core/common/options.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/framework/parallel_state/process_group.h"
#include "xllm/core/platform/platform.h"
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

  DiTRequestPolicy request_policy(const std::string& pipeline) const {
    std::ofstream(model_path_ / "model_index.json")
        << R"({"_class_name":")" << pipeline << R"("})";
    xllm::Options options;
    options.model_path(model_path_.string())
        .model_id("alias")
        .model_impl("python");
    return DiTModelPolicy::resolve_request(options);
  }

#if defined(USE_NPU)
  DiTPipelineOptions pipeline_options(const DiTModelLoader& loader,
                                      const DiTParallelArgs& parallel) const {
    const std::string impl = "python";
    return DiTModelPolicy::resolve(
        {parallel,
         loader,
         torch::TensorOptions().device(xllm::Platform::type_torch()),
         loader.get_model_type(),
         impl});
  }
#endif

  std::filesystem::path model_path_;
};

TEST_F(DiTModelLoaderTest, LoadsIndexedDiffusionModelWithoutRootConfig) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "MiniMaxH3ModularPipeline",
    "_diffusers_version": "0.36.0.dev0"
  })json";

  EXPECT_TRUE(
      DiTModelPolicy::initialize_config(model_path_, "minimax-h3").ok());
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

  EXPECT_TRUE(DiTModelPolicy::initialize_config(model_path_, "art").ok());
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "MiniMaxH3ImagePipeline");
  EXPECT_EQ(loader.get_torch_dtype(), "bfloat16");
#if defined(USE_NPU)
  const auto options = pipeline_options(loader, DiTParallelArgs{});
  // The image encoder requires an explicit single-rank binding.
  ASSERT_TRUE(options.encoder_tp.has_value());
  EXPECT_EQ(*options.encoder_tp, nullptr);
  EXPECT_FALSE(options.tp_broadcast.has_value());
  EXPECT_EQ(options.kwargs.count("task_type"), 0);
#endif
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
  const auto policy = DiTModelPolicy::resolve_request(options);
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

TEST_F(DiTModelLoaderTest, FluxVariantsRequireDifferentImageInputs) {
  const auto text = request_policy("FluxPipeline");
  const auto fill = request_policy("FluxFillPipeline");
  const auto control = request_policy("FluxControlPipeline");
  DiTRequestParams params;
  params.input_params.prompt = "A paper boat";
  EXPECT_EQ(text.validate(params), nullptr);
  EXPECT_NE(control.validate(params), nullptr);
  auto& media = params.input_params.media_sources;
  media.add("image", "image", torch::zeros({3, 32, 32}, torch::kUInt8));
  EXPECT_NE(text.validate(params), nullptr);
  EXPECT_EQ(control.validate(params), nullptr);
  EXPECT_NE(fill.validate(params), nullptr);
  media.add("mask_image", "image", torch::zeros({1, 32, 32}, torch::kUInt8));
  EXPECT_NE(control.validate(params), nullptr);
  EXPECT_EQ(fill.validate(params), nullptr);
}

TEST_F(DiTModelLoaderTest, FluxEnforcesCheckpointBlockBudgetBeforeInputs) {
  const auto transformer = model_path_ / "transformer";
  std::filesystem::create_directory(transformer);
  std::ofstream(transformer / "config.json")
      << R"({"num_layers":2,"num_single_layers":3})";
  auto& config = DiTModelConfig::get_instance();
  const bool saved = config.cache.enable_cache_dit();
  xllm::ScopeGuard restore([&] { config.cache.enable_cache_dit(saved); });
  config.cache.enable_cache_dit(true);
  const auto policy = request_policy("FluxPipeline");
  DiTRequestParams params;
  params.input_params.prompt = "An origami bird";
  auto& generation = params.generation_params;
  generation.enable_cache_dit = true;
  generation.cache_dit_params.fn_compute_blocks = 3;
  generation.cache_dit_params.bn_compute_blocks = 2;
  EXPECT_EQ(policy.validate(params), nullptr);
  generation.cache_dit_params.bn_compute_blocks = 3;
  generation.width = 17;
  EXPECT_STREQ(policy.validate(params),
               "Cache-DiT Fn + Bn exceeds the transformer block count");
}

TEST_F(DiTModelLoaderTest, Flux2KleinTakesTextInsteadOfPromptEmbeddings) {
  const auto flux2 = request_policy("Flux2Pipeline");
  const auto klein = request_policy("Flux2KleinPipeline");
  DiTRequestParams params;
  params.input_params.prompt = "A paper boat";
  EXPECT_NE(flux2.validate(params), nullptr);
  EXPECT_EQ(klein.validate(params), nullptr);
  params.input_params.tensor_sources.add("prompt_embed",
                                         torch::zeros({3, 1, 5120}));
  EXPECT_EQ(flux2.validate(params), nullptr);
  EXPECT_NE(klein.validate(params), nullptr);
}

TEST_F(DiTModelLoaderTest, MiniMaxH3AliasChecksReferencesForConfiguredTask) {
  auto& config = MiniMaxH3Config::get_instance();
  const std::string saved = config.dit_h3_task_type();
  xllm::ScopeGuard restore([&] { config.dit_h3_task_type(saved); });
  DiTRequestParams params;
  params.request_kind = DiTRequestKind::kVideo;
  params.generation_params.width = 64;
  params.generation_params.height = 64;
  params.input_params.tensor_sources.add(
      "prompt_embed",
      torch::zeros({1, 5120}),
      {{"prompt_token_tags", std::vector<int64_t>{1}}});
  config.dit_h3_task_type("fl2va");
  const auto fl2va = request_policy("MiniMaxH3ModularPipeline");
  ASSERT_TRUE(fl2va.video_request_policy.has_value());
  EXPECT_EQ(fl2va.video_request_policy->validate_references, nullptr);
  EXPECT_EQ(fl2va.validate(params), nullptr);

  config.dit_h3_task_type("ref2va");
  const auto ref2va = request_policy("MiniMaxH3ModularPipeline");
  ASSERT_TRUE(ref2va.video_request_policy.has_value());
  ASSERT_NE(ref2va.video_request_policy->validate_references, nullptr);
  EXPECT_STREQ(ref2va.validate(params),
               "MiniMax-H3 Ref2VA requires an image or video reference");
  params.input_params.media_sources.add(
      "image", "image", torch::zeros({3, 32, 32}, torch::kUInt8));
  EXPECT_EQ(ref2va.validate(params), nullptr);
}

TEST_F(DiTModelLoaderTest, MiniMaxH3ImageRequiresMatchingModularIndex) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ImagePipeline"})";
  EXPECT_EQ(DiTModelPolicy::initialize_config(model_path_, "art").code(),
            xllm::StatusCode::NOT_FOUND);
  std::ofstream(model_path_ / "modular_model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  EXPECT_EQ(DiTModelPolicy::initialize_config(model_path_, "art").code(),
            xllm::StatusCode::INVALID_ARGUMENT);
}

TEST_F(DiTModelLoaderTest, DetectsRegisteredPipelineWithoutVersion) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"FluxPipeline"})";
  EXPECT_TRUE(
      DiTModelPolicy::initialize_config(model_path_, "custom-name").ok());
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "FluxPipeline");
}

TEST_F(DiTModelLoaderTest,
       DetectsAndLoadsModularIndexWhenStandardIndexIsAbsent) {
  std::ofstream(model_path_ / "modular_model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  EXPECT_TRUE(
      DiTModelPolicy::initialize_config(model_path_, "minimax-h3").ok());
  DiTModelLoader modular(model_path_.string());
  EXPECT_EQ(modular.get_model_type(), "MiniMaxH3ModularPipeline");

  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"WanImageToVideoPipeline"})";
  EXPECT_TRUE(DiTModelPolicy::initialize_config(model_path_, "wan").ok());
  DiTModelLoader standard(model_path_.string());
  EXPECT_EQ(standard.get_model_type(), "WanImageToVideoPipeline");
}

TEST_F(DiTModelLoaderTest, CheckpointSelectsModelOptionsDespiteAlias) {
  google::FlagSaver flag_saver;
  auto& h3 = MiniMaxH3Config::get_instance();
  const std::string saved = h3.dit_h3_task_type();
  xllm::ScopeGuard restore([&] { h3.dit_h3_task_type(saved); });
  google::SetCommandLineOption("dit_h3_task_type", "ref2va");
  const auto index = model_path_ / "model_index.json";
  std::ofstream(index) << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  ASSERT_TRUE(DiTModelPolicy::initialize_config(model_path_, "alias").ok());
  nlohmann::ordered_json video = nlohmann::ordered_json::object();
  DiTModelConfig::get_instance().append_config_json(video);
  EXPECT_EQ(video.at("dit_h3_task_type"), "ref2va");
  const auto policy = request_policy("MiniMaxH3ModularPipeline");
  ASSERT_TRUE(policy.video_request_policy);
  EXPECT_EQ(policy.video_request_policy->task, "ref2va");

  std::ofstream(index) << R"({"_class_name":"Flux2KleinPipeline"})";
  ASSERT_TRUE(DiTModelPolicy::initialize_config(model_path_, "alias").ok());
  nlohmann::ordered_json image = nlohmann::ordered_json::object();
  DiTModelConfig::get_instance().append_config_json(image);
  EXPECT_FALSE(image.contains("dit_h3_task_type"));
}

TEST_F(DiTModelLoaderTest, RequiresIndexEvenForRegisteredModelIds) {
  std::ofstream(model_path_ / "config.json") << R"({"model_type":"qwen3"})";
  EXPECT_EQ(
      DiTModelPolicy::initialize_config(model_path_, "FluxPipeline").code(),
      xllm::StatusCode::NOT_FOUND);
}

TEST_F(DiTModelLoaderTest, RejectsInvalidOrUnsupportedDiffusionIndexes) {
  const auto path = model_path_ / "model_index.json";
  std::ofstream(path) << "{";
  EXPECT_EQ(DiTModelPolicy::initialize_config(model_path_, "broken").code(),
            xllm::StatusCode::INVALID_ARGUMENT);
  std::ofstream(path) << R"({"_class_name":42})";
  EXPECT_EQ(DiTModelPolicy::initialize_config(model_path_, "broken").code(),
            xllm::StatusCode::INVALID_ARGUMENT);
  std::ofstream(path)
      << R"({"_class_name":"CustomPipeline","_diffusers_version":"0.36.0"})";
  const auto status = DiTModelPolicy::initialize_config(model_path_, "custom");
  EXPECT_EQ(status.code(), xllm::StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("CustomPipeline"), std::string::npos);
  EXPECT_NE(status.message().find("Flux2KleinPipeline"), std::string::npos);
  RecordProperty("checkpoint_error", status.message());
  EXPECT_TRUE(
      DiTModelPolicy::initialize_config(model_path_, "FluxPipeline").ok());
}

TEST_F(DiTModelLoaderTest, RejectsUnsupportedOptionsBeforeWorkerSetup) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"Flux2KleinPipeline"})";
  xllm::Options options;
  options.model_path(model_path_.string())
      .model_id("FluxPipeline")
      .model_impl("python");
  EXPECT_EQ(DiTModelPolicy::resolve_request(options).required_batch_size, 1);
  auto& config = DiTModelConfig::get_instance();
  EXPECT_DEATH(
      {
        config.cache.enable_cache_dit(true);
        DiTModelPolicy::resolve_request(options);
      },
      "Cache-DiT requires .*FluxPipeline");
  EXPECT_DEATH(
      {
        config.dit_online_quantization("w8a8_dynamic");
        DiTModelPolicy::resolve_request(options);
      },
      "w8a8_dynamic requires .*MiniMaxH3ModularPipeline, "
      "WanImageToVideoPipeline");
  EXPECT_DEATH(
      {
        google::SetCommandLineOption("dit_minimax_h3_rainfusion_enabled",
                                     "true");
        DiTModelPolicy::initialize_config(model_path_, options.model_id());
        DiTModelPolicy::resolve_request(options);
      },
      "RainFusion requires Python MiniMax-H3");
  EXPECT_DEATH(
      {
        google::SetCommandLineOption("dit_minimax_h3_vae_decoder_partition",
                                     "true");
        DiTModelPolicy::initialize_config(model_path_, options.model_id());
        DiTModelPolicy::resolve_request(options);
      },
      "dit_minimax_h3_vae_decoder_partition requires Python MiniMax-H3");
}

#if defined(USE_NPU)
TEST_F(DiTModelLoaderTest, WorkerValidatesParallelismForSelectedPipeline) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"WanImageToVideoPipeline"})";
  DiTModelLoader loader(model_path_.string());
  DiTParallelArgs parallel;
  const std::string impl = "python";
  DiTModelContext context{
      parallel,
      loader,
      torch::TensorOptions().device(xllm::Platform::type_torch()),
      loader.get_model_type(),
      impl};
  EXPECT_EQ(DiTModelPolicy::resolve(context).tp_comm_name, nullptr);

  parallel.world_size = 2;
  parallel.sizes.tp = 2;
  parallel.sizes.vae = 2;
  EXPECT_DEATH(DiTModelPolicy::resolve(context),
               "Wan I2V requires a VAE group");
  context.model_type = "FluxPipeline";
  EXPECT_DEATH(DiTModelPolicy::resolve(context), "FLUX.1 requires one rank");
}

TEST_F(DiTModelLoaderTest, FluxPreloadsCacheOnlyWhenEnabled) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "FluxPipeline",
    "transformer": ["diffusers", "FluxTransformer2DModel"]
  })json";
  const auto transformer = model_path_ / "transformer";
  std::filesystem::create_directory(transformer);
  std::ofstream(transformer / "model.safetensors");
  std::ofstream(transformer / "config.json") << "{}";
  DiTModelLoader loader(model_path_.string());
  auto& config = DiTModelConfig::get_instance();
  const bool saved = config.cache.enable_cache_dit();
  xllm::ScopeGuard restore([&] { config.cache.enable_cache_dit(saved); });
  config.cache.enable_cache_dit(false);
  EXPECT_EQ(pipeline_options(loader, DiTParallelArgs{}).cache_dit,
            CacheDiTMode::ON_DEMAND);
  config.cache.enable_cache_dit(true);
  EXPECT_EQ(pipeline_options(loader, DiTParallelArgs{}).cache_dit,
            CacheDiTMode::PRELOAD);
}

TEST_F(DiTModelLoaderTest,
       WanForwardsCheckpointQuantizationWithoutOnlineQuantization) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "WanImageToVideoPipeline",
    "transformer": ["diffusers", "WanTransformer3DModel"]
  })json";
  const auto transformer = model_path_ / "transformer";
  std::filesystem::create_directory(transformer);
  std::ofstream(transformer / "model.safetensors");
  std::ofstream(transformer / "config.json") << "{}";
  std::ofstream(transformer / "quant_desc.json")
      << R"({"proj.weight":"W8A8_DYNAMIC"})";
  DiTModelLoader loader(model_path_.string());
  const auto options = pipeline_options(loader, DiTParallelArgs{});
  EXPECT_FALSE(std::get<bool>(options.kwargs.at("w8a8_enabled")));
  ASSERT_TRUE(options.component_quantization.has_value());
  const auto* args = options.component_quantization->at("transformer");
  EXPECT_EQ(args->quant_descs().at("proj.weight"), "W8A8_DYNAMIC");
}

TEST_F(DiTModelLoaderTest, WanResolvesSparseAttentionAndSpOverlapPerWorker) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"WanImageToVideoPipeline"})";
  DiTModelLoader loader(model_path_.string());
  auto& config = DiTModelConfig::get_instance();
  const DiTModelConfig saved = config;
  xllm::ScopeGuard restore([&] { config = saved; });
  config.kernel.dit_sparse_attention_enabled(true);
  config.kernel.dit_sparse_attention_sparse_start_step(3);
  config.parallel.dit_sp_communication_overlap(true);
  config.cache.enable_cache_dit(true);
  DiTParallelArgs parallel;
  const auto single = pipeline_options(loader, parallel);
  EXPECT_EQ(single.cache_dit, CacheDiTMode::ON_DEMAND);
  EXPECT_EQ(single.sp_exchange_async, nullptr);
  const auto& rainfusion =
      std::get<DiTPipelineOptions::Dictionary>(single.kwargs.at("rainfusion"));
  EXPECT_EQ(std::get<int64_t>(rainfusion.at("start_step")), 3);

  parallel.world_size = 2;
  parallel.sizes.sp = 2;
  parallel.sp = std::make_unique<xllm::ProcessGroup>(
      /*rank=*/0, parallel.sizes.sp, torch::kCPU);
  EXPECT_EQ(pipeline_options(loader, parallel).sp_exchange_async,
            parallel.sp.get());
  config.parallel.dit_sp_communication_overlap(false);
  config.kernel.dit_sparse_attention_enabled(false);
  const auto dense = pipeline_options(loader, parallel);
  EXPECT_EQ(dense.sp_exchange_async, nullptr);
  EXPECT_EQ(dense.kwargs.count("rainfusion"), 0);
}

TEST_F(DiTModelLoaderTest, WanSelectsExpertsFromCheckpointComponents) {
  auto& config = DiTModelConfig::get_instance();
  const std::string saved = config.vae.dit_vae_decode_dtype();
  xllm::ScopeGuard restore([&] { config.vae.dit_vae_decode_dtype(saved); });
  config.vae.dit_vae_decode_dtype("bf16");
  DiTParallelArgs parallel;
  parallel.world_size = 2;
  parallel.sizes.tp = 2;
  parallel.tp = std::make_unique<xllm::ProcessGroup>(
      /*rank=*/0, /*world_size=*/2, torch::kCPU);
  for (const char* name : {"transformer", "transformer_2"}) {
    const auto path = model_path_ / name;
    std::filesystem::create_directory(path);
    std::ofstream(path / "config.json") << "{}";
    std::ofstream(path / "model.safetensors");
  }
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "WanImageToVideoPipeline",
    "transformer": ["diffusers", "WanTransformer3DModel"]
  })json";
  DiTModelLoader single_loader(model_path_.string());
  const auto single = pipeline_options(single_loader, parallel);
  EXPECT_FALSE(std::get<bool>(single.kwargs.at("dual_transformer")));
  EXPECT_EQ(std::get<std::string>(single.kwargs.at("vae_decode_dtype")),
            "bf16");
  EXPECT_EQ(single.tp_comm_name, parallel.tp.get());
  EXPECT_EQ(single.tp_collectives, nullptr);

  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "WanImageToVideoPipeline",
    "transformer": ["diffusers", "WanTransformer3DModel"],
    "transformer_2": ["diffusers", "WanTransformer3DModel"]
  })json";
  DiTModelLoader dual_loader(model_path_.string());
  const auto dual = pipeline_options(dual_loader, parallel);
  EXPECT_TRUE(std::get<bool>(dual.kwargs.at("dual_transformer")));
}

TEST_F(DiTModelLoaderTest, SharedVideoEncoderBindsOnlyParticipatingRanks) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  DiTModelLoader loader(model_path_.string());
  auto& config = MiniMaxH3Config::get_instance();
  const MiniMaxH3Config saved = config;
  xllm::ScopeGuard restore([&] { config = saved; });
  config.dit_h3_task_type("fl2va");
  config.video.dit_video_encoder_device("shared");
  config.video.dit_video_encoder_parallel("tp");
  config.vae.dit_vae_decode_dtype("fp16");
  for (int32_t rank : {0, 2}) {
    DiTParallelArgs parallel;
    parallel.rank = rank;
    parallel.world_size = 4;
    parallel.sizes.tp = 4;
    parallel.sizes.vae = 4;
    parallel.sizes.text_encoder_tp = 2;
    parallel.world = std::make_unique<xllm::ProcessGroup>(
        rank, parallel.world_size, torch::kCPU);
    parallel.tp = std::make_unique<xllm::ProcessGroup>(
        rank, parallel.sizes.tp, torch::kCPU);
    parallel.vae = std::make_unique<xllm::ProcessGroup>(
        rank, parallel.sizes.vae, torch::kCPU);
    const int32_t encoder_size = parallel.sizes.text_encoder_tp;
    parallel.text_encoder_tp = std::make_unique<xllm::ProcessGroup>(
        rank % encoder_size, encoder_size, torch::kCPU);
    const auto options = pipeline_options(loader, parallel);
    EXPECT_TRUE(std::get<bool>(options.kwargs.at("video_vae_fp16")));
    EXPECT_EQ(options.encoder_broadcast, parallel.world.get());
    EXPECT_EQ(options.tp_collectives, parallel.tp.get());
    EXPECT_EQ(options.tp_broadcast, parallel.tp.get());
    if (rank == 0) {
      EXPECT_EQ(options.encoder_tp, parallel.text_encoder_tp.get());
    } else {
      EXPECT_FALSE(options.encoder_tp.has_value());
    }
  }
}

TEST_F(DiTModelLoaderTest, QwenImageEditLoadsTransformerDtype) {
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "QwenImageEditPlusPipeline",
    "transformer": ["diffusers", "QwenImageTransformer2DModel"]
  })json";
  const auto transformer = model_path_ / "transformer";
  std::filesystem::create_directory(transformer);
  std::ofstream(transformer / "model.safetensors");
  std::ofstream(transformer / "config.json") << "{}";
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_torch_dtype(), "bfloat16");
  const auto options = pipeline_options(loader, DiTParallelArgs{});
  EXPECT_EQ(std::get<int64_t>(options.kwargs.at("vae_image_size")),
            DiTModelConfig::get_instance().vae.dit_vae_image_size());
  EXPECT_EQ(options.kwargs.count("vae_decode_dtype"), 0);
  EXPECT_FALSE(options.component_quantization.has_value());
  EXPECT_EQ(options.kwargs.count("w8a8_enabled"), 0);
  EXPECT_EQ(options.cache_dit, CacheDiTMode::DISABLED);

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
  EXPECT_EQ(DiTModelPolicy::resolve_model_type(kModelType, "minimax-h3"),
            kModelType);
  EXPECT_EQ(DiTModelPolicy::resolve_model_type("UnknownPipeline", "custom"),
            "custom");
}

TEST_F(DiTModelLoaderTest, VideoDecodePrecisionDependsOnPipeline) {
  auto& config = DiTModelConfig::get_instance();
  const std::string saved = config.vae.dit_vae_decode_dtype();
  xllm::ScopeGuard restore([&] { config.vae.dit_vae_decode_dtype(saved); });

  config.vae.dit_vae_decode_dtype("fp32");
  EXPECT_EQ(request_policy("QwenImageEditPipeline").required_batch_size, 1);
  EXPECT_EQ(request_policy("WanImageToVideoPipeline").required_batch_size, 1);
  EXPECT_TRUE(request_policy("MiniMaxH3ModularPipeline").video_request_policy);

  config.vae.dit_vae_decode_dtype("bf16");
  EXPECT_EQ(request_policy("WanImageToVideoPipeline").required_batch_size, 1);
  EXPECT_DEATH(request_policy("MiniMaxH3ModularPipeline"),
               "requires Python Wan I2V");
  EXPECT_DEATH(request_policy("QwenImageEditPipeline"),
               "requires Python Wan I2V");

  config.vae.dit_vae_decode_dtype("fp16");
  if (xllm::Platform::is_npu()) {
    EXPECT_TRUE(
        request_policy("MiniMaxH3ModularPipeline").video_request_policy);
  } else {
    EXPECT_DEATH(request_policy("MiniMaxH3ModularPipeline"), "on Ascend NPU");
  }
  EXPECT_DEATH(request_policy("WanImageToVideoPipeline"),
               "requires Python MiniMax-H3");
  EXPECT_DEATH(request_policy("QwenImageEditPipeline"),
               "requires Python MiniMax-H3");
}

TEST_F(DiTModelLoaderTest, RejectsUnsupportedVideoDecodeBeforeWorkerSetup) {
  std::ofstream(model_path_ / "model_index.json")
      << R"({"_class_name":"MiniMaxH3ModularPipeline"})";
  xllm::Options options;
  options.model_path(model_path_.string()).model_id("minimax-h3");
  options.model_impl("native");
  EXPECT_FALSE(DiTModelPolicy::resolve_request(options).required_batch_size);
  const auto resolve = [&](const std::string& impl) {
    DiTModelConfig::get_instance().vae.dit_vae_decode_dtype("bf16");
    options.model_impl(impl);
    DiTModelPolicy::resolve_request(options);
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
    DiTModelConfig::get_instance().vae.dit_vae_decode_dtype(dtype);
    DiTModelPolicy::resolve(context);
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

TEST_F(DiTModelLoaderTest, QwenImageEditPoliciesDistinguishReferenceCounts) {
  const auto edit = request_policy("QwenImageEditPipeline");
  const auto plus = request_policy("QwenImageEditPlusPipeline");
  DiTRequestParams params;
  params.input_params.prompt = "Change the background";
  auto& media = params.input_params.media_sources;
  EXPECT_NE(edit.validate(params), nullptr);
  EXPECT_NE(plus.validate(params), nullptr);
  media.add("unknown", "image", torch::zeros({3, 32, 48}, torch::kUInt8));
  EXPECT_EQ(edit.validate(params), nullptr);
  EXPECT_EQ(plus.validate(params), nullptr);
  media.add("second", "image", torch::zeros({3, 64, 80}, torch::kUInt8));
  EXPECT_NE(edit.validate(params), nullptr);
  EXPECT_EQ(plus.validate(params), nullptr);
  media.add("clip", "video", torch::zeros({1, 3, 32, 32}, torch::kUInt8));
  EXPECT_NE(plus.validate(params), nullptr);
}

TEST_F(DiTModelLoaderTest, QwenImageEditValidatesPackedLatentsBeforeBatching) {
  const auto policy = request_policy("QwenImageEditPlusPipeline");
  DiTRequestParams params;
  params.input_params.media_sources.add(
      "image", "image", torch::zeros({3, 64, 64}, torch::kUInt8));
  auto& tensors = params.input_params.tensor_sources;
  tensors.add("prompt_embed", torch::zeros({5, 3584}));
  tensors.add("latent", torch::zeros({24, 64}));
  params.generation_params.width = 96;
  params.generation_params.height = 64;
  EXPECT_EQ(policy.validate(params), nullptr);
  params.generation_params.height = 65;
  EXPECT_NE(policy.validate(params), nullptr);
  params.generation_params.height = 80;
  EXPECT_NE(policy.validate(params), nullptr);
  params.generation_params.height = 64;
  tensors.add("negative_prompt_embed", torch::zeros({6, 512}));
  EXPECT_NE(policy.validate(params), nullptr);
}

TEST_F(DiTModelLoaderTest, WanI2VRequiresOneLatentRowPerVaeRank) {
  auto& config = DiTModelConfig::get_instance();
  const int32_t saved = config.parallel.vae_size();
  xllm::ScopeGuard restore([&] { config.parallel.vae_size(saved); });
  config.parallel.vae_size(4);
  const auto parallel = request_policy("WanImageToVideoPipeline");
  config.parallel.vae_size(1);
  const auto single = request_policy("WanImageToVideoPipeline");

  DiTRequestParams params;
  params.request_kind = DiTRequestKind::kVideo;
  params.input_params.prompt = "A sunrise";
  params.generation_params.height = 16;
  ASSERT_NE(single.validate(params), nullptr);
  EXPECT_STREQ(parallel.validate(params), single.validate(params));
  params.input_params.media_sources.add(
      "image", "image", torch::zeros({3, 32, 32}, torch::kUInt8));
  EXPECT_EQ(single.validate(params), nullptr);
  EXPECT_STREQ(parallel.validate(params),
               "Python Wan I2V requires at least one latent row per VAE rank");
  params.generation_params.height = 32;
  EXPECT_EQ(parallel.validate(params), nullptr);
  params.generation_params.height = 48;  // Six rows can be split unevenly.
  EXPECT_EQ(parallel.validate(params), nullptr);
}

TEST(DiTModelPolicyTest, PythonWanResolvesAlias) {
  constexpr char kModelType[] = "WanImageToVideoPipeline";
  EXPECT_EQ(DiTModelPolicy::resolve_model_type(kModelType, "wan-i2v"),
            kModelType);
}

}  // namespace
}  // namespace xllm_omni
