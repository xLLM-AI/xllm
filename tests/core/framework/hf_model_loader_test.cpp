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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/dit_model_loader.h"
#include "core/framework/model_loader/hf_model_args.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/speculative/draft_config.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/util/json_reader.h"
#include "core/util/utils.h"
#include "models/model_registry.h"

namespace xllm {

namespace {

class HFModelLoaderBackendTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string directory_template =
        (std::filesystem::temp_directory_path() / "xllm_loader_backend_XXXXXX")
            .string();
    ASSERT_NE(mkdtemp(directory_template.data()), nullptr);
    model_path_ = directory_template;
    std::ofstream(model_path_ / "config.json") << R"json({
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "model_type": "qwen3_5",
      "image_token_id": 3,
      "video_token_id": 4,
      "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32,
        "layer_types": ["full_attention", "linear_attention"]
      },
      "vision_config": {
        "model_type": "qwen3_5",
        "depth": 2,
        "hidden_size": 16,
        "num_heads": 2
      }
    })json";
    std::ofstream(model_path_ / "tokenizer_config.json") << "{}";
    // These tests inspect metadata; tensor payloads are not loaded.
    std::ofstream(model_path_ / "model.safetensors");
  }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(model_path_, error);
    EXPECT_FALSE(error) << error.message();
  }

  std::filesystem::path model_path_;
};

TEST_F(HFModelLoaderBackendTest, LoadsIndexedDiffusionModelWithoutRootConfig) {
  std::filesystem::remove(model_path_ / "config.json");
  std::ofstream(model_path_ / "model_index.json") << R"json({
    "_class_name": "MiniMaxH3ModularPipeline",
    "_diffusers_version": "0.36.0.dev0"
  })json";

  EXPECT_EQ(get_model_backend(model_path_), "dit");
  EXPECT_EQ(get_model_type(model_path_), "MiniMaxH3ModularPipeline");
  DiTModelLoader loader(model_path_.string());
  EXPECT_EQ(loader.get_model_type(), "MiniMaxH3ModularPipeline");
}

#if defined(USE_NPU)
TEST_F(HFModelLoaderBackendTest, QwenImageEditLoadsTransformerDtype) {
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

TEST_F(HFModelLoaderBackendTest, QwenImageEditUsesProcessorTokenizer) {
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

TEST_F(HFModelLoaderBackendTest, ReadsSpeculatorsCaptureLayerBoundaries) {
  const auto config_path = model_path_ / "config.json";
  std::ofstream(config_path)
      << R"json({"mask_token_id":1,"eagle_aux_hidden_state_layer_ids":[2,32,61]})json";
  ModelArgs args;
  args.vocab_size(/*value=*/2);
  apply_block_diffusion_target_config(args, model_path_.string());
  EXPECT_EQ(args.layers_to_capture(), (std::vector<int32_t>{1, 31, 60}));
  std::ofstream(config_path)
      << R"json({"mask_token_id":1,"eagle_aux_hidden_state_layer_ids":[0]})json";
  EXPECT_DEATH(apply_block_diffusion_target_config(args, model_path_.string()),
               "Embedding capture");
}

#if defined(USE_NPU)
TEST_F(HFModelLoaderBackendTest, EagleTargetCaptureUsesCheckpointBoundaries) {
  std::ofstream(model_path_ / "config.json")
      << R"json({"eagle_aux_hidden_state_layer_ids":[2,32,61]})json";
  const auto adapt_args = build_target_model_args_adapter(
      /*algorithm=*/"Eagle3", model_path_.string());
  ASSERT_TRUE(adapt_args);
  JsonReader target_config;
  for (const char* model_type : {"qwen3_5_text", "qwen3_5"}) {
    ModelArgs args;
    args.model_type(model_type).n_layers(64).hidden_size(8);
    adapt_args(args, target_config);
    EXPECT_EQ(args.layers_to_capture(), (std::vector<int32_t>{1, 31, 60}));
    EXPECT_EQ(AuxHiddenCapture::aux_hidden_dim(args), 24);
  }
}

TEST_F(HFModelLoaderBackendTest, EagleTargetCaptureDefaultsAndExplicitLayers) {
  std::ofstream(model_path_ / "config.json") << "{}";
  const auto adapt_args = build_target_model_args_adapter(
      /*algorithm=*/"Eagle3", model_path_.string());
  ASSERT_TRUE(adapt_args);
  JsonReader target_config;
  ModelArgs args;
  args.n_layers(32).hidden_size(8);
  adapt_args(args, target_config);
  EXPECT_EQ(args.layers_to_capture(), (std::vector<int32_t>{1, 15, 28}));
  EXPECT_EQ(AuxHiddenCapture::aux_hidden_dim(args), 24);

  args.layers_to_capture({2, 7});
  adapt_args(args, target_config);
  EXPECT_EQ(args.layers_to_capture(), (std::vector<int32_t>{2, 7}));
  EXPECT_EQ(AuxHiddenCapture::aux_hidden_dim(args), 16);
}
#endif

TEST_F(HFModelLoaderBackendTest, BlockTargetCaptureRequiresCheckpointLayers) {
  std::ofstream(model_path_ / "config.json")
      << R"json({"mask_token_id":1,"target_layer_ids":[5,19,33,47,61]})json";
  ModelArgs args;
  args.n_layers(64).hidden_size(8).vocab_size(2).layers_to_capture({0});
  apply_block_diffusion_target_config(args, model_path_.string());
  EXPECT_EQ(args.layers_to_capture(),
            (std::vector<int32_t>{5, 19, 33, 47, 61}));
  EXPECT_EQ(AuxHiddenCapture::aux_hidden_dim(args), 40);

  std::ofstream(model_path_ / "config.json")
      << R"json({"mask_token_id":1})json";
  EXPECT_DEATH(apply_block_diffusion_target_config(args, model_path_.string()),
               "requires.*target_layer_ids");
}

TEST_F(HFModelLoaderBackendTest, ExplicitVlmAndTextLoadersCanCoexist) {
  if (!ModelRegistry::get_causalvlm_factory(/*name=*/"qwen3_5",
                                            /*implementation=*/"native")) {
    GTEST_SKIP() << "Requires Qwen3.5 vision model registration";
  }
  auto visual = ModelLoader::create(model_path_.string(), /*backend=*/"vlm");
  auto text = ModelLoader::create(model_path_.string(), /*backend=*/"llm");

  EXPECT_TRUE(visual->model_args().supports_multimodal());
  EXPECT_FALSE(text->model_args().supports_multimodal());
  EXPECT_EQ(visual->model_args().model_type(), "qwen3_5");
  EXPECT_EQ(visual->model_args().mm_hidden_size(), 16);
  EXPECT_EQ(visual->model_args().mm_num_hidden_layers(), 2);
  EXPECT_EQ(visual->model_args().image_token_id(), 3);
  EXPECT_EQ(text->model_args().model_type(), "qwen3_5_text");
  EXPECT_EQ(text->model_args().mm_hidden_size(), 0);
}

TEST_F(HFModelLoaderBackendTest, ValidatesResolvedLinearAttentionHeadDims) {
  const auto config_path = model_path_ / "config.json";
  JsonReader reader;
  ASSERT_TRUE(reader.parse(config_path.string()));
  auto& config = reader.mutable_data();
  auto& text_config = config.at("text_config");

  ModelArgs defaults;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &defaults));
  EXPECT_EQ(defaults.linear_key_head_dim(), 128);
  EXPECT_EQ(defaults.linear_value_head_dim(), 128);

  text_config["linear_key_head_dim"] = 64;
  text_config["linear_value_head_dim"] = 128;
  std::ofstream(config_path) << config;
  ModelArgs asymmetric;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &asymmetric));
  EXPECT_EQ(asymmetric.linear_key_head_dim(), 64);
  EXPECT_EQ(asymmetric.linear_value_head_dim(), 128);

  text_config["linear_key_head_dim"] = 0;
  std::ofstream(config_path) << config;
  ModelArgs invalid_key;
  EXPECT_FALSE(
      load_hf_model_args(model_path_, /*backend=*/"llm", &invalid_key));

  text_config["linear_key_head_dim"] = 64;
  text_config["linear_value_head_dim"] = -1;
  std::ofstream(config_path) << config;
  ModelArgs invalid_value;
  EXPECT_FALSE(
      load_hf_model_args(model_path_, /*backend=*/"llm", &invalid_value));
}

TEST_F(HFModelLoaderBackendTest, LoadsKimiK3AttentionLayers) {
  std::ofstream(model_path_ / "config.json") << R"json({
    "model_type": "kimi_k3",
    "dtype": "float16",
    "text_config": {
      "model_type": "kimi_linear",
      "dtype": "bfloat16",
      "num_hidden_layers": 93,
      "num_attention_heads": 96,
      "num_key_value_heads": 96,
      "q_lora_rank": 1536,
      "kv_lora_rank": 512,
      "qk_nope_head_dim": 128,
      "qk_rope_head_dim": 64,
      "v_head_dim": 128,
      "mla_use_nope": true,
      "mla_use_output_gate": true,
      "linear_attn_config": {
        "full_attn_layers": [
          4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48,
          52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93
        ],
        "kda_layers": [
          1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23,
          25, 26, 27, 29, 30, 31, 33, 34, 35, 37, 38, 39, 41, 42, 43,
          45, 46, 47, 49, 50, 51, 53, 54, 55, 57, 58, 59, 61, 62, 63,
          65, 66, 67, 69, 70, 71, 73, 74, 75, 77, 78, 79, 81, 82, 83,
          85, 86, 87, 89, 90, 91
        ],
        "num_heads": 96,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": true,
        "gate_lower_bound": -5.0
      }
    }
  })json";

  ModelArgs args;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  EXPECT_EQ(args.model_type(), "kimi_k3");
  EXPECT_EQ(args.dtype(), "bfloat16");
  EXPECT_EQ(args.n_layers(), 93);
  const auto& layers = args.layer_types();
  ASSERT_EQ(layers.size(), 93);
  EXPECT_EQ(std::count(layers.begin(), layers.end(), "full_attention"), 24);
  EXPECT_EQ(std::count(layers.begin(), layers.end(), "linear_attention"), 69);
  EXPECT_TRUE(is_linear_attention_layer(args, /*layer_id=*/0));
  EXPECT_TRUE(is_full_attention_layer(args, /*layer_id=*/3));
  EXPECT_TRUE(is_linear_attention_layer(args, /*layer_id=*/90));
  EXPECT_TRUE(is_full_attention_layer(args, /*layer_id=*/91));
  EXPECT_TRUE(is_full_attention_layer(args, /*layer_id=*/92));

  EXPECT_TRUE(args.enable_mla());
  EXPECT_TRUE(args.mla_use_nope());
  EXPECT_TRUE(args.attn_output_gate());
  EXPECT_EQ(args.n_heads(), 96);
  EXPECT_EQ(args.n_kv_heads(), 96);
  EXPECT_EQ(args.q_lora_rank(), 1536);
  EXPECT_EQ(args.kv_lora_rank(), 512);
  EXPECT_EQ(args.qk_nope_head_dim(), 128);
  EXPECT_EQ(args.qk_rope_head_dim(), 64);
  EXPECT_EQ(args.head_dim(), 192);
  EXPECT_EQ(args.v_head_dim(), 128);
  EXPECT_EQ(args.linear_num_key_heads(), 96);
  EXPECT_EQ(args.linear_num_value_heads(), 96);
  EXPECT_EQ(args.linear_key_head_dim(), 128);
  EXPECT_EQ(args.linear_value_head_dim(), 128);
  EXPECT_EQ(args.linear_conv_kernel_dim(), 4);
  EXPECT_TRUE(args.linear_use_full_rank_gate());
}

nlohmann::json kimi_k3_config() {
  return {{"model_type", "kimi_k3"},
          {"torch_dtype", "float16"},
          {"text_config",
           {{"num_hidden_layers", 4},
            {"mamba_ssm_dtype", "float32"},
            {"linear_attn_config",
             {{"full_attn_layers", {3, 1}},
              {"kda_layers", {4, 2}},
              {"num_heads", 8},
              {"head_dim", 64},
              {"gate_lower_bound", -3.0},
              {"short_conv_kernel_size", 3}}}}}};
}

TEST_F(HFModelLoaderBackendTest, MapsKimiK3LayersByNumber) {
  std::ofstream(model_path_ / "config.json") << kimi_k3_config();
  ModelArgs args;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  EXPECT_EQ(args.layer_types(),
            (std::vector<std::string>{"full_attention",
                                      "linear_attention",
                                      "full_attention",
                                      "linear_attention"}));
  EXPECT_EQ(args.dtype(), "float16");
  EXPECT_EQ(args.mamba_ssm_dtype(), "float32");
  EXPECT_EQ(args.linear_num_key_heads(), 8);
  EXPECT_EQ(args.linear_value_head_dim(), 64);
  EXPECT_EQ(args.linear_conv_kernel_dim(), 3);
  EXPECT_FLOAT_EQ(args.linear_lower_bound(), -3.0f);
}

TEST_F(HFModelLoaderBackendTest, RejectsInvalidKimiK3AttentionLayers) {
  auto config = kimi_k3_config();
  auto& linear = config["text_config"]["linear_attn_config"];
  const nlohmann::json invalid_kda_layers[] = {
      {4}, {4, 3}, {4, 4}, {0, 2}, {5, 2}, {4.5, 2}, "4,2", nullptr};
  for (const auto& layers : invalid_kda_layers) {
    SCOPED_TRACE(layers.dump());
    linear["kda_layers"] = layers;
    std::ofstream(model_path_ / "config.json") << config;
    ModelArgs args;
    EXPECT_FALSE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  }
}

TEST_F(HFModelLoaderBackendTest, ResolvesCompleteAttentionLayerTypes) {
  const auto config_path = model_path_ / "config.json";
  JsonReader reader;
  ASSERT_TRUE(reader.parse(config_path.string()));
  auto& config = reader.mutable_data();
  auto& text_config = config.at("text_config");
  text_config.erase("layer_types");
  text_config["full_attention_interval"] = 2;
  std::ofstream(config_path) << config;

  ModelArgs implicit;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &implicit));
  EXPECT_EQ(implicit.layer_types(),
            (std::vector<std::string>{"linear_attention", "full_attention"}));

  text_config["layer_types"] = {"attention", "linear_attention"};
  std::ofstream(config_path) << config;
  ModelArgs explicit_types;
  ASSERT_TRUE(
      load_hf_model_args(model_path_, /*backend=*/"llm", &explicit_types));
  EXPECT_EQ(explicit_types.layer_types(),
            (std::vector<std::string>{"full_attention", "linear_attention"}));
}

TEST_F(HFModelLoaderBackendTest, RejectsInvalidAttentionLayerTypes) {
  const auto config_path = model_path_ / "config.json";
  JsonReader reader;
  ASSERT_TRUE(reader.parse(config_path.string()));
  auto& config = reader.mutable_data();
  auto& text_config = config.at("text_config");
  for (const std::vector<std::string>& layer_types :
       {std::vector<std::string>{"full_attention"},
        std::vector<std::string>{
            "full_attention", "linear_attention", "full_attention"},
        std::vector<std::string>{"full_attention", "liner_attention"}}) {
    SCOPED_TRACE(nlohmann::json(layer_types).dump());
    text_config["layer_types"] = layer_types;
    std::ofstream(config_path) << config;
    ModelArgs args;
    EXPECT_FALSE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  }
}

TEST_F(HFModelLoaderBackendTest, VlmBackendKeepsTextOnlyCheckpointTextOnly) {
  std::ofstream(model_path_ / "config.json") << R"json({
    "architectures": ["Qwen3_5ForCausalLM"],
    "model_type": "qwen3_5_text",
    "hidden_size": 8,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "vocab_size": 32
  })json";
  auto loader = ModelLoader::create(model_path_.string(), /*backend=*/"vlm");

  EXPECT_FALSE(loader->model_args().supports_multimodal());
  EXPECT_EQ(loader->model_args().model_type(), "qwen3_5_text");
  EXPECT_EQ(loader->model_args().mm_hidden_size(), 0);
}

}  // namespace

TEST(HFModelLoaderTest, DisplayNameDoesNotOverrideNestedModelType) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json({
    "model_name": "draft-checkpoint",
    "transformer_layer_config": {"model_type": "qwen3"}
  })json"));

  EXPECT_EQ(get_model_type(reader, "/tmp/draft-checkpoint"), "qwen3");
}

TEST(HFModelLoaderTest, Qwen35DenseBackendAwareModelTypeSelection) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "image_token_id": 248056,
      "model_type": "qwen3_5",
      "text_config": {
        "model_type": "qwen3_5_text"
      },
      "video_token_id": 248057,
      "vision_config": {
        "model_type": "qwen3_5"
      }
    }
  )json"));

  const std::filesystem::path fake_model_path("/tmp/Qwen3.5-9B");
  EXPECT_EQ(get_model_type(reader, fake_model_path), "qwen3_5_text");
  EXPECT_EQ(get_model_type(reader, fake_model_path, ModelLoadMode::TEXT_ONLY),
            "qwen3_5_text");
  EXPECT_EQ(
      get_model_type(reader, fake_model_path, ModelLoadMode::ALLOW_MULTIMODAL),
      "qwen3_5");
  EXPECT_EQ(ModelRegistry::get_model_backend("qwen3_5_text"), "llm");
}

TEST(HFModelLoaderTest, Qwen35MoeBackendAwareModelTypeSelection) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "architectures": ["Qwen3_5MoeForConditionalGeneration"],
      "image_token_id": 248056,
      "model_type": "qwen3_5_moe",
      "text_config": {
        "model_type": "qwen3_5_moe_text",
        "num_experts": 256,
        "num_experts_per_tok": 8
      },
      "video_token_id": 248057,
      "vision_config": {
        "model_type": "qwen3_5_moe"
      }
    }
  )json"));

  const std::filesystem::path fake_model_path("/tmp/Qwen3.5-MoE");
  EXPECT_EQ(get_model_type(reader, fake_model_path), "qwen3_5_moe_text");
  EXPECT_EQ(get_model_type(reader, fake_model_path, ModelLoadMode::TEXT_ONLY),
            "qwen3_5_moe_text");
  EXPECT_EQ(
      get_model_type(reader, fake_model_path, ModelLoadMode::ALLOW_MULTIMODAL),
      "qwen3_5_moe");
  EXPECT_EQ(ModelRegistry::get_model_backend("qwen3_5_moe_text"), "llm");
}

#if defined(USE_MLU)
TEST(HFModelLoaderTest, Glm5NextRootArgsLoadNativeMluFields) {
  ModelArgsLoader loader = ModelRegistry::get_model_args_loader("glm5_next");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "glm5_next",
      "text_config": {
        "num_hidden_layers": 4,
        "layer_types": [
          "linear_attention",
          "linear_attention",
          "linear_attention",
          "deepseek_sparse_attention"
        ],
        "mlp_layer_types": ["dense", "dense", "dense", "sparse"],
        "index_kpool": 4,
        "index_kpool_compress": true,
        "index_kpool_always_select_tail": true
      }
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.index_kpool(), 4);
  EXPECT_TRUE(args.index_kpool_compress());
  EXPECT_TRUE(args.index_kpool_always_select_tail());
  EXPECT_EQ(args.mlp_layer_types(),
            (std::vector<std::string>{"dense", "dense", "dense", "sparse"}));
}

TEST(HFModelLoaderTest, Glm5NextRootTypeHasNativeMluRegistration) {
  EXPECT_EQ(ModelRegistry::get_model_backend("glm5_next"), "llm");
  CausalLMFactory factory = ModelRegistry::get_causallm_factory(
      /*name=*/"glm5_next", /*implementation=*/"native");
  EXPECT_TRUE(static_cast<bool>(factory));
}

TEST(HFModelLoaderTest, Qwen35MoeRootTypeHasCausalModelFactory) {
  CausalLMFactory factory = ModelRegistry::get_causallm_factory(
      /*name=*/"qwen3_5_moe", /*implementation=*/"native");
  EXPECT_TRUE(static_cast<bool>(factory));
}
#endif

TEST(HFModelLoaderTest, LoadCompressedTensorsFp8StaticConfig) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "quantization_config": {
        "config_groups": {
          "group_0": {
            "input_activations": {
              "dynamic": false,
              "num_bits": 8,
              "type": "float"
            },
            "weights": {
              "num_bits": 8,
              "type": "float"
            }
          }
        },
        "ignore": [
          "lm_head",
          "model.layers.1.mlp.down_proj"
        ],
        "quant_method": "compressed-tensors"
      }
    }
  )json"));

  QuantArgs quant_args;
  ASSERT_TRUE(load_quant_cfg(reader, quant_args));
  EXPECT_EQ(quant_args.quant_method(), kQuantMethodFp8);
  EXPECT_EQ(quant_args.bits(), 8);
  EXPECT_EQ(quant_args.moe_weight_bits(), 8);
  EXPECT_FALSE(quant_args.activation_dynamic());
  ASSERT_EQ(quant_args.ignored_modules().size(), 2);
  EXPECT_EQ(quant_args.ignored_modules()[0], "lm_head");
  EXPECT_EQ(quant_args.ignored_modules()[1], "model.layers.1.mlp.down_proj");
}

TEST(HFModelLoaderTest, KeepLegacyFp8ConfigUnchanged) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "quantization_config": {
        "activation_scheme": "static",
        "quant_method": "fp8"
      }
    }
  )json"));

  QuantArgs quant_args;
  ASSERT_TRUE(load_quant_cfg(reader, quant_args));
  EXPECT_EQ(quant_args.quant_method(), kQuantMethodFp8);
  EXPECT_FALSE(quant_args.activation_dynamic());
}

#if defined(USE_NPU)
TEST(HFModelLoaderTest, Eagle3DraftVocabSizeWinsOverFullVocab) {
  constexpr char kModelType[] = "qwen3_eagle3";
  auto loader = ModelRegistry::get_model_args_loader(kModelType);
  ASSERT_NE(loader, nullptr);
  const std::pair<int64_t, int64_t> cases[] = {{4, 4}, {0, 16}};
  for (const auto& [draft_vocab_size, expected_vocab] : cases) {
    SCOPED_TRACE("draft_vocab_size=" + std::to_string(draft_vocab_size));
    JsonReader reader;
    reader.mutable_data() =
        nlohmann::json{{"model_type", kModelType},
                       {"vocab_size", 16},
                       {"text_config", {{"vocab_size", 32}}},
                       {"draft_vocab_size", draft_vocab_size}};
    ModelArgs args;
    ASSERT_TRUE(loader(reader, &args));
    EXPECT_EQ(args.vocab_size(), expected_vocab);
  }
}
#endif

#if defined(USE_NPU)
TEST_F(HFModelLoaderBackendTest, RejectsInvalidIndexerSchedules) {
  const auto config_path = model_path_ / "config.json";
  for (const std::vector<std::string>& types :
       {std::vector<std::string>{"full"},
        std::vector<std::string>{"full", "shared"},
        std::vector<std::string>{"full", "invalid"}}) {
    SCOPED_TRACE(nlohmann::json(types).dump());
    std::ofstream(config_path) << nlohmann::json{
        {"model_type", "glm5_next"},
        {"text_config",
         {{"num_hidden_layers", 2},
          {"layer_types", {"linear_attention", "deepseek_sparse_attention"}},
          {"linear_attn_config", {{"num_heads", 4}, {"head_dim", 128}}},
          {"indexer_types", types}}}};
    ModelArgs args;
    EXPECT_FALSE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  }
}

TEST_F(HFModelLoaderBackendTest, ValidatesLayerAndIndexerCounts) {
  const auto config_path = model_path_ / "config.json";
  nlohmann::json config = {{"model_type", "glm_moe_dsa_mtp"},
                           {"num_hidden_layers", 0},
                           {"index_n_heads", 32}};
  std::ofstream(config_path) << config;
  ModelArgs empty;
  EXPECT_FALSE(load_hf_model_args(model_path_, /*backend=*/"llm", &empty));

  config["num_hidden_layers"] = 1;
  config["index_n_heads"] = -1;
  std::ofstream(config_path) << config;
  ModelArgs invalid;
  EXPECT_FALSE(load_hf_model_args(model_path_, /*backend=*/"llm", &invalid));

  config["index_n_heads"] = 0;
  std::ofstream(config_path) << config;
  ModelArgs dense;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &dense));
  CacheLayoutOptions options;
  options.block_size = 128;
  const ModelCacheLayout layout(dense, options);
  EXPECT_EQ(layout.layer(0).kv_source, 0);
  EXPECT_TRUE(layout.indexer_layers().empty());
}

TEST_F(HFModelLoaderBackendTest, KeepsStepReuseSeparateFromLayerSharing) {
  std::ofstream(model_path_ / "config.json") << R"json({
    "model_type": "glm_moe_dsa_mtp",
    "num_hidden_layers": 1,
    "index_topk_pattern": "S",
    "index_share_for_mtp_iteration": true
  })json";
  ModelArgs args;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  EXPECT_EQ(args.index_topk_pattern(), "S");
  EXPECT_TRUE(args.index_share_for_mtp_iteration());
  CacheLayoutOptions options;
  options.block_size = 128;
  options.cache_namespace = CacheNamespace::SPEC_DRAFT;
  const ModelCacheLayout layout(args, options);
  EXPECT_EQ(layout.indexer_layers(), (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.layer(0).topk_source, 0);
}

TEST(HFModelLoaderTest, AppendedMtpDoesNotInheritBackboneIndexerSharing) {
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .n_layers(4)
      .num_nextn_predict_layers(2)
      .index_n_heads(1)
      .index_head_dim(16)
      .index_topk(8)
      .index_topk_pattern("FSFS");
  const auto adapt = build_draft_model_args_adapter(/*algorithm=*/"mtp",
                                                    /*model_impl=*/"python");
  JsonReader config;
  ASSERT_TRUE(config.parse_text("{}"));
  adapt(args, config);
  ASSERT_EQ(args.n_layers(), 2);
  CacheLayoutOptions options;
  options.block_size = 16;
  options.cache_namespace = CacheNamespace::SPEC_DRAFT;
  const ModelCacheLayout layout(args, options);
  EXPECT_EQ(layout.indexer_layers(), (std::vector<int32_t>{0, 1}));
  EXPECT_EQ(layout.layer(1).topk_source, 1);
}

TEST_F(HFModelLoaderBackendTest, ResolvesGlmPagedAttentionLabels) {
  std::ofstream(model_path_ / "config.json") << R"json({
    "model_type": "glm5_next",
    "text_config": {
      "num_hidden_layers": 4,
      "layer_types": [
        "linear_attention", "attention",
        "deepseek_sparse_attention", "full_attention"
      ],
      "linear_attn_config": {"num_heads": 4, "head_dim": 128}
    }
  })json";
  ModelArgs args;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  EXPECT_EQ(args.layer_types(),
            (std::vector<std::string>{"linear_attention",
                                      "deepseek_sparse_attention",
                                      "deepseek_sparse_attention",
                                      "deepseek_sparse_attention"}));
}

TEST_F(HFModelLoaderBackendTest,
       Glm5NextAppendedMtpMatchesExportedCacheLayout) {
  const auto adapt_args =
      build_draft_model_args_adapter(/*algorithm=*/"mTp", /*model_impl=*/{});
  std::ofstream(model_path_ / "config.json") << R"json({
    "model_type": "glm5_3_flash",
    "text_config": {
      "num_hidden_layers": 45,
      "num_nextn_predict_layers": 1,
      "index_share_for_mtp_iteration": true,
      "index_kpool_compress": true,
      "linear_attn_config": {
        "num_heads": 64,
        "head_dim": 128,
        "short_conv_kernel_size": 4
      }
    }
  })json";
  auto appended =
      ModelLoader::create(model_path_.string(), /*backend=*/"llm", adapt_args);
  const ModelArgs& appended_args = appended->model_args();
  EXPECT_EQ(appended_args.model_type(), "glm5_next_mtp");
  EXPECT_EQ(appended_args.mtp_start_layer_idx(), 45);
  EXPECT_EQ(appended_args.index_topk_pattern(), "S");

  std::ofstream(model_path_ / "config.json") << R"json({
    "model_type": "glm5_next_mtp",
    "text_config": {
      "num_hidden_layers": 1,
      "num_nextn_predict_layers": 1,
      "first_k_dense_replace": 0,
      "layer_types": ["deepseek_sparse_attention"],
      "mlp_layer_types": ["sparse"],
      "indexer_types": ["full"],
      "index_kpool_compress": true,
      "linear_attn_config": {
        "num_heads": 64,
        "head_dim": 128,
        "short_conv_kernel_size": 4
      }
    }
  })json";
  auto exported =
      ModelLoader::create(model_path_.string(), /*backend=*/"llm", adapt_args);
  const ModelArgs& exported_args = exported->model_args();
  EXPECT_EQ(exported_args.mtp_start_layer_idx(), -1);

  KVCacheEstimateOptions cache_options;
  cache_options.cache_size_in_bytes = 1024 * 1024;
  cache_options.block_size = 128;
  cache_options.world_size = 8;
  cache_options.n_local_kv_heads = 8;
  cache_options.max_seqs_per_batch = 16;
  const KVCacheCapacity exported_capacity =
      estimate_kv_cache_capacity(exported_args, cache_options);
  const KVCacheCapacity appended_capacity =
      estimate_kv_cache_capacity(appended_args, cache_options);
  const KVCacheShape exported_shape(
      exported_capacity, exported_args, cache_options.world_size);
  const KVCacheShape appended_shape(
      appended_capacity, appended_args, cache_options.world_size);
  EXPECT_EQ(appended_capacity.n_layers(), 1);
  EXPECT_EQ(appended_capacity.linear_cache_size_in_bytes(), 0);
  EXPECT_GT(appended_capacity.n_blocks(), 0);
  EXPECT_EQ(appended_capacity.n_blocks(), exported_capacity.n_blocks());
  EXPECT_EQ(appended_shape.key_cache_shape(), exported_shape.key_cache_shape());
  EXPECT_EQ(appended_shape.value_cache_shape(),
            exported_shape.value_cache_shape());
  ASSERT_TRUE(appended_shape.has_index_cache_shape());
  EXPECT_EQ(appended_shape.index_cache_shape(),
            exported_shape.index_cache_shape());
}
TEST_F(HFModelLoaderBackendTest,
       Glm5NextNativeMtpRejectsUnsupportedLayerCount) {
  std::ofstream(model_path_ / "config.json") << R"json({
    "model_type": "glm5_next",
    "text_config": {
      "num_hidden_layers": 45,
      "num_nextn_predict_layers": 2,
      "linear_attn_config": {"num_heads": 64, "head_dim": 128}
    }
  })json";
  const auto adapt_args =
      build_draft_model_args_adapter(/*algorithm=*/"MTP", /*model_impl=*/{});
  EXPECT_DEATH(
      ModelLoader::create(model_path_.string(), /*backend=*/"llm", adapt_args),
      "exactly one");
}
#if defined(USE_NPU)
TEST_F(HFModelLoaderBackendTest, Glm5DSparkSpeculatorsArgsPreserveMlaGeometry) {
  std::ofstream(model_path_ / "config.json") << R"json({
    "architectures": ["Glm5DSparkForCausalLM"],
    "speculators_model_type": "dspark",
    "dtype": "bfloat16",
    "markov_rank": 256,
    "enable_confidence_head": true,
    "confidence_head_with_markov": true,
    "transformer_layer_config": {
      "model_type": "glm5_dspark",
      "hidden_size": 6144,
      "num_hidden_layers": 5,
      "num_attention_heads": 64,
      "num_key_value_heads": 64,
      "head_dim": 64,
      "q_lora_rank": 2048,
      "kv_lora_rank": 512,
      "qk_nope_head_dim": 192,
      "qk_rope_head_dim": 64,
      "v_head_dim": 256,
      "rope_parameters": {"rope_theta": 8000000}
    }
  })json";
  ModelArgs args;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  EXPECT_EQ(args.model_type(), "glm5_dspark");
  EXPECT_EQ(args.dtype(), "bfloat16");
  EXPECT_EQ(args.n_layers(), 5);
  EXPECT_EQ(args.n_heads(), 64);
  EXPECT_EQ(args.n_kv_heads(), 1);
  EXPECT_EQ(args.head_dim(), 256);
  EXPECT_EQ(args.kv_lora_rank(), 512);
  EXPECT_EQ(args.rotary_dim(), 64);
  EXPECT_EQ(args.index_topk(), 0);
  EXPECT_EQ(args.markov_rank(), 256);
  EXPECT_FLOAT_EQ(args.rope_theta(), 8000000.0f);
  EXPECT_TRUE(args.enable_mla());
}
#endif

TEST_F(HFModelLoaderBackendTest, Qwen3DSparkLoadsSlidingWindow) {
  const auto adapt_args =
      build_draft_model_args_adapter(/*algorithm=*/"dspark", /*model_impl=*/{});
  using Case = std::tuple<int32_t, std::optional<bool>, int32_t>;
  for (const auto& [sliding_window, causal, expected_window] :
       {Case{2048, std::nullopt, 2048}, Case{-1, true, 0}}) {
    nlohmann::json layer_config{{"model_type", "qwen3"},
                                {"use_sliding_window", true},
                                {"sliding_window", sliding_window}};
    if (causal) {
      layer_config["causal"] = *causal;
    }
    std::ofstream(model_path_ / "config.json") << nlohmann::json{
        {"speculators_model_type", "dspark"},
        {"transformer_layer_config", std::move(layer_config)}};
    auto loader = ModelLoader::create(
        model_path_.string(), /*backend=*/"llm", adapt_args);
    EXPECT_EQ(loader->model_args().sliding_window(), expected_window);
    EXPECT_EQ(loader->model_args().attention_args().causal(),
              causal.value_or(false));
  }
}

TEST(HFModelLoaderTest, Qwen38DSparkPreservesYarnGeometry) {
  auto loader = ModelRegistry::get_model_args_loader("qwen3");
  ASSERT_NE(loader, nullptr);
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "qwen3",
      "hidden_size": 5120,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "sliding_window": null,
      "rope_theta": 10000000,
      "rope_scaling": {
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0
      }
    }
  )json"));
  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.head_dim(), 128);
  EXPECT_EQ(args.rope_scaling_rope_type(), "yarn");
  EXPECT_FLOAT_EQ(args.rope_scaling_factor(), 32.0f);
  EXPECT_EQ(args.rope_scaling_original_max_position_embeddings(), 8192);
  EXPECT_EQ(args.rope_scaling_beta_fast(), 32);
  EXPECT_EQ(args.rope_scaling_beta_slow(), 1);
}

TEST(HFModelLoaderTest, Qwen3DFlash2AcceptsArrayEosTokenIds) {
  constexpr char kModelType[] = "qwen3";
  auto loader = ModelRegistry::get_model_args_loader(kModelType);
  ASSERT_NE(loader, nullptr);

  const std::vector<int32_t> eos_tokens{154820, 154827, 154829};
  JsonReader reader;
  reader.mutable_data() = nlohmann::json{{"model_type", kModelType},
                                         {"eos_token_id", eos_tokens},
                                         {"dflash_config",
                                          {{"block_size", 8},
                                           {"conv_group_size", 16},
                                           {"conv_kernel_size", 2},
                                           {"selector_rank", 256},
                                           {"selector_top_k", 16}}}};

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.eos_token_id(), eos_tokens.front());
  EXPECT_EQ(args.eos_token_id_vec(), eos_tokens);
  EXPECT_EQ(args.stop_token_ids(),
            std::unordered_set<int32_t>(eos_tokens.begin(), eos_tokens.end()));
  EXPECT_EQ(args.dflash2_selector_top_k(), 16);
}

TEST(HFModelLoaderTest, Qwen3DFlash2ReadsFlatBlockGeometry) {
  auto loader = ModelRegistry::get_model_args_loader("qwen3");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "qwen3",
      "block_size": 5,
      "conv_group_size": 2,
      "conv_kernel_size": 3,
      "selector_rank": 128,
      "selector_top_k": 7
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.dflash2_conv_group_size(), 2);
  EXPECT_EQ(args.dflash2_conv_kernel_size(), 3);
  EXPECT_EQ(args.dflash2_selector_rank(), 128);
  EXPECT_EQ(args.dflash2_selector_top_k(), 7);
}

TEST(HFModelLoaderTest, GlmMoeDsaMtpPreservesLayerTypeMetadata) {
  auto loader = ModelRegistry::get_model_args_loader("glm_moe_dsa_mtp");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "glm_moe_dsa_mtp",
      "num_hidden_layers": 1,
      "indexer_types": ["full"],
      "mlp_layer_types": ["dense"],
      "index_topk_pattern": "S",
      "index_share_for_mtp_iteration": true
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.indexer_types(), std::vector<std::string>({"full"}));
  EXPECT_EQ(args.mlp_layer_types(), std::vector<std::string>({"dense"}));
  EXPECT_EQ(args.index_topk_pattern(), "S");
}
TEST_F(HFModelLoaderBackendTest, DeepseekV4DSparkModelArgsFrom0731Config) {
  std::ofstream(model_path_ / "config.json") << R"json(
    {
      "model_type": "deepseek_v4",
      "hidden_size": 4096,
      "num_hidden_layers": 43,
      "num_attention_heads": 32,
      "num_key_value_heads": 1,
      "compress_ratios": [1],
      "block_size": 5,
      "dspark_markov_rank": 256,
      "dspark_noise_token_id": 128799,
      "dspark_target_layer_ids": [40, 41, 42]
    }
  )json";
  const auto adapt_args =
      build_draft_model_args_adapter(/*algorithm=*/"dspark", /*model_impl=*/{});
  auto loader =
      ModelLoader::create(model_path_.string(), /*backend=*/"llm", adapt_args);
  const auto& args = loader->model_args();
  EXPECT_EQ(args.model_type(), "deepseek_v4_dspark");
  EXPECT_EQ(args.n_layers(), 3);
  EXPECT_EQ(args.markov_rank(), 256);
  EXPECT_EQ(args.compress_ratios(), (std::vector<int32_t>{1, 1, 1}));
}
TEST(HFModelLoaderTest, DeepseekV41ModelArgsFromConfig) {
  auto loader = ModelRegistry::get_model_args_loader("deepseek_v41");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "deepseek_v41",
      "text_config": {
        "num_hidden_layers": 6,
        "num_nextn_predict_layers": 2,
        "sliding_window": 128,
        "compress_ratios": [0, 0, 2, 2, 1, 1, 0, 0],
        "kv_source_layer_ids": [4, 2, 4]
      }
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));

  EXPECT_EQ(args.compress_ratios(),
            std::vector<int32_t>({0, 0, 2, 2, 1, 1, 0, 0}));
  EXPECT_EQ(args.kv_source_layer_ids(), std::vector<int32_t>({2, 4}));
  EXPECT_EQ(args.n_layers(), 6);
  EXPECT_EQ(args.num_nextn_predict_layers(), 2);
#if defined(USE_NPU)
  EXPECT_TRUE(args.enable_swa_bounded_replay());
  const auto adapt = build_draft_model_args_adapter(/*algorithm=*/"dspark",
                                                    /*model_impl=*/"python");
  adapt(args, reader);
  EXPECT_EQ(args.model_type(), kDeepseekV41DSparkModelType);
  EXPECT_FALSE(args.enable_swa_bounded_replay());
#endif
}

TEST(HFModelLoaderDeathTest, DeepseekV41RejectsInvalidHistorySources) {
  const auto loader = ModelRegistry::get_model_args_loader("deepseek_v41");
  ASSERT_NE(loader, nullptr);
  const auto load = [&loader](const std::vector<int32_t>& kv,
                              const std::vector<int32_t>& index) {
    const nlohmann::json config{{"model_type", "deepseek_v41"},
                                {"text_config",
                                 {{"num_hidden_layers", 4},
                                  {"compress_ratios", {0, 1, 2, 2, 1}},
                                  {"kv_source_layer_ids", kv},
                                  {"index_source_layer_ids", index}}}};
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text(config.dump()));
    ModelArgs args;
    (void)loader(reader, &args);
  };
  EXPECT_DEATH(load({2}, {1, 2}), "no preceding KV source");
  EXPECT_DEATH(load({2}, {3}), "must also be an index source");
  EXPECT_DEATH(load({2}, {2, 4}), "Index source outside active layers");
  EXPECT_DEATH(load({4}, {}), "KV source outside active layers");
}

TEST(HFModelLoaderDeathTest, DeepseekV41RejectsMismatchedSwaWindow) {
  auto loader = ModelRegistry::get_model_args_loader("deepseek_v41");
  ASSERT_NE(loader, nullptr);
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "deepseek_v41",
      "text_config": {
        "num_hidden_layers": 1,
        "compress_ratios": [0],
        "sliding_window": 256
      }
    }
  )json"));
  EXPECT_DEATH(
      {
        KVCacheConfig::get_instance().block_size(128);
        ModelArgs args;
        (void)loader(reader, &args);
      },
      "window_size must match block_size");
}
#endif

#if defined(USE_NPU) || defined(USE_MLU)
TEST_F(HFModelLoaderBackendTest, Qwen35MtpModelArgsFromDraftConfig) {
  for (const auto& [model_type, n_layers] :
       {std::pair{"qwen3_5_mtp", 1}, std::pair{"qwen3_5_moe_mtp", 2}}) {
    SCOPED_TRACE(model_type);
    std::ofstream(model_path_ / "config.json") << nlohmann::json{
        {"model_type", model_type},
        {"text_config",
         {{"mtp_num_hidden_layers", n_layers},
          {"layer_types",
           std::vector<std::string>(n_layers,
                                    /*value=*/"linear_attention")}}}};

    ModelArgs args;
    ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
    EXPECT_EQ(args.model_type(), model_type);
    EXPECT_EQ(args.num_nextn_predict_layers(), n_layers);
    EXPECT_EQ(args.n_layers(), n_layers);
    EXPECT_EQ(args.layer_types(),
              std::vector<std::string>(n_layers, /*value=*/"full_attention"));
  }
}

TEST_F(HFModelLoaderBackendTest, Qwen35MtpUsesFullAttentionPredictionLayers) {
  for (const auto& [target_type, draft_type] :
       {std::pair{"qwen3_5_text", "qwen3_5_mtp"},
        std::pair{"qwen3_5_moe_text", "qwen3_5_moe_mtp"}}) {
    SCOPED_TRACE(target_type);
    std::ofstream(model_path_ / "config.json")
        << nlohmann::json{{"model_type", target_type},
                          {"text_config",
                           {{"num_hidden_layers", 4},
                            {"mtp_num_hidden_layers", 2},
                            {"layer_types",
                             {"linear_attention",
                              "linear_attention",
                              "linear_attention",
                              "full_attention"}}}}};
    const auto adapt_args =
        build_draft_model_args_adapter(/*algorithm=*/"mTp", /*model_impl=*/{});
    auto loader = ModelLoader::create(
        model_path_.string(), /*backend=*/"llm", adapt_args);
    const ModelArgs& args = loader->model_args();
    EXPECT_EQ(args.model_type(), draft_type);
    EXPECT_EQ(args.n_layers(), 2);
    EXPECT_FALSE(has_linear_attention_layers(args));
  }
}
#endif

#if defined(USE_CUDA)
TEST_F(HFModelLoaderBackendTest, MiMoMtpModelArgsFromExportedConfig) {
  // export_mtp.py sets num_hidden_layers = mtp_layer_count (1) in the exported
  // config, matching mtp_layers.0.* weight layout loaded by MiMoMtpModelImpl.
  std::ofstream(model_path_ / "config.json") << R"json(
    {
      "model_type": "mimo_mtp",
      "num_hidden_layers": 1,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "hidden_size": 4096,
      "intermediate_size": 11008,
      "rope_theta": 640000.0,
      "num_nextn_predict_layers": 1
    }
  )json";

  ModelArgs args;
  ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
  EXPECT_EQ(args.model_type(), "mimo_mtp");
  EXPECT_EQ(args.n_layers(), 1);
  EXPECT_EQ(args.n_heads(), 32);
  EXPECT_EQ(args.n_kv_heads(), std::optional<int64_t>(8));
  EXPECT_EQ(args.hidden_size(), 4096);
  EXPECT_EQ(args.intermediate_size(), 11008);
  EXPECT_FLOAT_EQ(args.rope_theta(), 640000.0f);
  EXPECT_EQ(args.num_nextn_predict_layers(), 1);
  // head_dim is derived from hidden_size / n_heads when absent from config
  EXPECT_EQ(args.head_dim(), 128);
  EXPECT_EQ(args.stop_token_ids(),
            std::unordered_set<int32_t>({args.eos_token_id()}));
}
#endif  // USE_CUDA

TEST(HFModelLoaderTest, LoadCompressedTensorsInt8Scheme) {
  struct TestCase {
    const char* name;
    const char* config;
    bool is_w8a8_dynamic;
  };
  const TestCase test_cases[] = {
      {"dynamic_activation",
       R"json(
         {
           "quantization_config": {
             "config_groups": {
               "group_0": {
                 "input_activations": {
                   "dynamic": true,
                   "num_bits": 8,
                   "type": "int"
                 },
                 "weights": {
                   "dynamic": false,
                   "num_bits": 8,
                   "type": "int"
                 }
               }
             },
             "ignore": [
               "lm_head",
               "model.layers.0.self_attn.o_proj"
             ],
             "quant_method": "compressed-tensors"
           }
         }
       )json",
       true},
      {"static_activation",
       R"json(
         {
           "quantization_config": {
             "config_groups": {
               "group_0": {
                 "input_activations": {
                   "dynamic": false,
                   "num_bits": 8,
                   "type": "int"
                 },
                 "weights": {
                   "dynamic": false,
                   "num_bits": 8,
                   "type": "int"
                 }
               }
             },
             "quant_method": "compressed-tensors"
           }
         }
       )json",
       false},
  };

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text(test_case.config));

    QuantArgs quant_args;
    EXPECT_EQ(load_quant_cfg(reader, quant_args), test_case.is_w8a8_dynamic);
    EXPECT_EQ(quant_args.quant_method(), "compressed-tensors");
    EXPECT_EQ(quant_args.is_compressed_tensors_w8a8_dynamic(),
              test_case.is_w8a8_dynamic);
    if (test_case.is_w8a8_dynamic) {
      EXPECT_EQ(quant_args.bits(), 8);
      EXPECT_EQ(quant_args.moe_weight_bits(), 8);
      EXPECT_TRUE(quant_args.activation_dynamic());
      ASSERT_EQ(quant_args.ignored_modules().size(), 2);
      EXPECT_EQ(quant_args.ignored_modules()[0], "lm_head");
      EXPECT_EQ(quant_args.ignored_modules()[1],
                "model.layers.0.self_attn.o_proj");
    }
  }
}

TEST(HFModelLoaderTest, LoadCompressedTensorsWithoutSmooth) {
  JsonReader reader;
  const std::string config = R"json({"quantization_config": {
    "quant_method": "compressed-tensors", "format": "int-quantized",
    "ignore": ["lm_head", "re:.*mlp\\.gate$"],
    "config_groups": {"group_0": {
      "targets": ["Linear"],
      "weights": {"type": "int", "num_bits": 8, "dynamic": false,
                  "strategy": "channel", "symmetric": true,
                  "preserve_smooth": false},
      "input_activations": {"type": "int", "num_bits": 8, "dynamic": true,
                            "strategy": "token", "symmetric": true}
    }}
  }})json";
  std::string text = config;
  ASSERT_TRUE(reader.parse_text(text));
  QuantArgs args;
  ASSERT_TRUE(load_quant_cfg(reader, args));
  EXPECT_EQ(args.quant_method(), "compressed-tensors");
  EXPECT_TRUE(args.is_compressed_tensors_w8a8_dynamic());
  EXPECT_EQ(args.bits(), 8);
  EXPECT_EQ(args.moe_weight_bits(), 8);
  EXPECT_TRUE(args.is_sym());
  EXPECT_TRUE(args.should_ignore_module("model.layers.0.mlp.gate"));
  text.replace(text.find("\"channel\""), 9, "\"group\"");
  ASSERT_TRUE(reader.parse_text(text));
  EXPECT_FALSE(load_quant_cfg(reader, args));
}

TEST(HFModelLoaderTest, LoadCompressedTensorsPreservedSmooth) {
  const auto base = nlohmann::json::parse(R"json({
    "quant_method": "compressed-tensors",
    "config_groups": {"group_0": {
      "weights": {"type": "int", "num_bits": 8},
      "input_activations": {"type": "int", "num_bits": 8, "dynamic": true}
    }}
  })json");
  for (const std::string& key : {"quantization_config", "compression_config"}) {
    for (const std::string& target : {"weights", "input_activations"}) {
      auto config = base;
      config["config_groups"]["group_0"][target]["preserve_smooth"] = true;
      SCOPED_TRACE(key + ": " + config.dump());
      JsonReader reader;
      ASSERT_TRUE(reader.parse_text(nlohmann::json({{key, config}}).dump()));
      QuantArgs args;
      EXPECT_EQ(load_quant_cfg(reader, args), target == "weights");
      if (target == "weights") {
        EXPECT_TRUE(args.for_module("model.layers.0.self_attn.o_proj")
                        .preserve_smooth());
      }
    }
  }
}

TEST(HFModelLoaderTest, LoadCompressedTensorsConfigAlias) {
  for (const std::string& key : {"quantization_config", "compression_config"}) {
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text("{\"" + key + R"json(": {
      "quant_method": "compressed-tensors",
      "ignore": ["lm_head"],
      "config_groups": {"group_0": {
        "weights": {"type": "int", "num_bits": 8},
        "input_activations": {"type": "int", "num_bits": 8, "dynamic": true}
      }}
    }})json"));
    QuantArgs args;
    ASSERT_TRUE(load_quant_cfg(reader, args));
    EXPECT_EQ(args.quant_method(), "compressed-tensors");
    EXPECT_TRUE(args.is_compressed_tensors_w8a8_dynamic());
    EXPECT_TRUE(args.is_sym());
    EXPECT_TRUE(args.should_ignore_module("lm_head"));
  }
}

TEST(HFModelLoaderTest, RejectUnsupportedCompressedTensorsScheme) {
  const auto base = nlohmann::json::parse(R"json({
    "quant_method": "compressed-tensors",
    "config_groups": {"group_0": {
      "weights": {"type": "int", "num_bits": 8},
      "input_activations": {"type": "int", "num_bits": 8, "dynamic": true}
    }}
  })json");
  const std::vector<nlohmann::json> overrides = {
      {{"format", "pack-quantized"}},
      {{"kv_cache_scheme", {{"num_bits", 8}}}},
      {{"transform_config", {{"rotation", true}}}},
      {{"config_groups", nullptr}},
      {{"config_groups", {{"group_0", {{"weights", {{"symmetric", false}}}}}}}},
      {{"config_groups",
        {{"group_0", {{"input_activations", {{"strategy", "tensor"}}}}}}}},
      {{"config_groups",
        {{"group_0", {{"targets", nlohmann::json::array()}}}}}}};
  for (const auto& patch : overrides) {
    auto config = base;
    config.merge_patch(patch);
    SCOPED_TRACE(config.dump());
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text(
        nlohmann::json({{"quantization_config", config}}).dump()));
    QuantArgs args;
    EXPECT_FALSE(load_quant_cfg(reader, args));
  }
}

#if defined(USE_NPU)
TEST_F(HFModelLoaderBackendTest, LoadsSpeculatorsEagle3Draft) {
  const std::pair<nlohmann::json, bool> cases[] = {
      {{{"model_type", "qwen3"}}, true},
      {{{"model_type", "qwen3"}, {"use_qk_norm", false}}, false},
      {{{"model_type", "llama"}}, false}};
  for (const auto& [layer_config, use_qk_norm] : cases) {
    SCOPED_TRACE(layer_config.dump());
    std::ofstream(model_path_ / "config.json")
        << nlohmann::json{{"model_type", "speculators"},
                          {"speculators_model_type", "eagle3"},
                          {"transformer_layer_config", layer_config}};
    ModelArgs args;
    ASSERT_TRUE(load_hf_model_args(model_path_, /*backend=*/"llm", &args));
    EXPECT_EQ(args.model_type(), "qwen3_eagle3");
    EXPECT_EQ(args.use_qk_norm(), use_qk_norm);
  }
}

TEST_F(HFModelLoaderBackendTest, RejectsEagle3WithoutLayerConfig) {
  std::ofstream(model_path_ / "config.json")
      << R"json({"model_type":"speculators","speculators_model_type":"eagle3"})json";
  ModelArgs args;
  EXPECT_DEATH(load_hf_model_args(model_path_, /*backend=*/"llm", &args),
               "transformer_layer_config");
}
#endif

namespace {
nlohmann::json mixed_quant_config() {
  return nlohmann::json::parse(R"json(
    {
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "ignore": ["re:.*mlp\\.gate$", "re:.*norm$"],
        "config_groups": {
          "dense_w8a8": {
            "format": "int-quantized",
            "targets": ["re:.*self_attn\\.(q_b_proj|o_proj)$",
                        "re:.*mlp\\.shared_experts\\..*proj$"],
            "weights": {
              "type": "int", "num_bits": 8, "dynamic": false,
              "strategy": "channel", "symmetric": true,
              "preserve_smooth": true
            },
            "input_activations": {
              "type": "int", "num_bits": 8, "dynamic": true,
              "strategy": "token", "symmetric": true,
              "preserve_smooth": false
            }
          },
          "experts_w4a8": {
            "format": "int4-le-pack-quantized",
            "targets": ["re:.*layers\\.[0-9]+\\.mlp\\.experts\\.[0-9]+\\.(gate_proj|up_proj|down_proj)$"],
            "weights": {
              "type": "int", "num_bits": 4, "dynamic": false,
              "strategy": "group", "group_size": 128, "symmetric": true,
              "preserve_smooth": true
            },
            "input_activations": {
              "type": "int", "num_bits": 8, "dynamic": true,
              "strategy": "token", "symmetric": true,
              "preserve_smooth": false
            }
          }
        }
      }
    }
  )json");
}
}  // namespace

TEST(HFModelLoaderTest, LoadCompressedTensorsMixedPrecision) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(mixed_quant_config().dump()));

  QuantArgs args;
  ASSERT_TRUE(load_quant_cfg(reader, args));
  EXPECT_EQ(args.quant_method(), "compressed-tensors");
  EXPECT_EQ(args.compressed_groups().size(), 2);
  EXPECT_TRUE(args.is_compressed_tensors_w8a8_dynamic());
  EXPECT_EQ(args.bits(), 8);
  const auto expert_args =
      args.for_module("model.layers.3.mlp.experts.7.gate_proj");
  EXPECT_EQ(expert_args.bits(), 4);
  EXPECT_EQ(expert_args.moe_weight_bits(), 4);
  EXPECT_EQ(expert_args.group_size(), 128);
  EXPECT_TRUE(args.activation_dynamic());
  EXPECT_TRUE(args.should_ignore_module("model.layers.0.mlp.gate"));
  EXPECT_EQ(args.for_module("model.layers.3.self_attn.o_proj").bits(), 8);
  const auto shared_args =
      args.for_module("model.layers.3.mlp.shared_experts.up_proj");
  EXPECT_EQ(shared_args.bits(), 8);
  EXPECT_FALSE(shared_args.quant_method().empty());
  EXPECT_TRUE(
      args.for_module("model.layers.3.mlp.gate").quant_method().empty());
  EXPECT_TRUE(args.for_module("model.layers.3.self_attn.kv_b_proj")
                  .quant_method()
                  .empty());
  EXPECT_TRUE(
      args.for_module("model.layers.3.self_attn.o_proj").preserve_smooth());
  EXPECT_FALSE(
      args.for_module("model.layers.3.self_attn.kv_b_proj").preserve_smooth());
  EXPECT_FALSE(args.for_module("model.layers.3.mlp.gate").preserve_smooth());
}

TEST(HFModelLoaderTest, ValidateMixedPrecisionModuleSelection) {
  const std::vector<std::string> targets = {
      R"(re:.*layers\.[0-9]+\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$)",
      R"(re:.*layers\.(3|7)\.mlp\.experts\.0\.(up_proj|gate_proj)$)",
      "model.layers.3.mlp.experts.0.gate_proj"};
  for (const auto& target : targets) {
    SCOPED_TRACE(target);
    auto config = mixed_quant_config();
    config["quantization_config"]["config_groups"]["experts_w4a8"]["targets"] =
        {target};
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text(config.dump()));
    QuantArgs args;
    ASSERT_TRUE(load_quant_cfg(reader, args));
    EXPECT_EQ(args.for_module("model.layers.3.mlp.experts.0.gate_proj").bits(),
              4);
    EXPECT_EQ(args.for_module("model.layers.46.mlp.experts.0.gate_proj")
                  .quant_method()
                  .empty(),
              target != targets.front());
  }
}

TEST(HFModelLoaderTest, ResolveGroupsIndependentlyOfNamesAndSmooth) {
  for (const std::string format : {"mixed-precision", "int-quantized"}) {
    for (bool dense_smooth : {false, true}) {
      for (bool expert_smooth : {false, true}) {
        auto config = mixed_quant_config();
        auto& quant = config["quantization_config"];
        quant["format"] = format;
        auto& groups = quant["config_groups"];
        groups["attention"] = groups["dense_w8a8"];
        groups["routed"] = groups["experts_w4a8"];
        groups.erase("dense_w8a8");
        groups.erase("experts_w4a8");
        groups["attention"]["weights"]["preserve_smooth"] = dense_smooth;
        groups["routed"]["weights"]["preserve_smooth"] = expert_smooth;
        JsonReader reader;
        ASSERT_TRUE(reader.parse_text(config.dump()));
        QuantArgs args;
        ASSERT_TRUE(load_quant_cfg(reader, args));
        const auto dense = args.for_module("model.layers.3.self_attn.o_proj");
        const auto expert =
            args.for_module("model.layers.3.mlp.experts.0.up_proj");
        EXPECT_EQ(dense.bits(), 8);
        EXPECT_EQ(dense.preserve_smooth(), dense_smooth);
        EXPECT_EQ(expert.bits(), 4);
        EXPECT_EQ(expert.preserve_smooth(), expert_smooth);
      }
    }
  }
}

TEST(HFModelLoaderTest, SingleGroupDefaultsWithoutSmooth) {
  auto config = mixed_quant_config();
  auto& groups = config["quantization_config"]["config_groups"];
  groups.erase("experts_w4a8");
  groups["dense_w8a8"]["weights"].erase("preserve_smooth");
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(config.dump()));
  QuantArgs args;
  ASSERT_TRUE(load_quant_cfg(reader, args));
  const auto local = args.for_module("model.layers.3.self_attn.o_proj");
  EXPECT_EQ(local.bits(), 8);
  EXPECT_FALSE(local.preserve_smooth());
  EXPECT_TRUE(args.for_module("model.layers.3.mlp.experts.0.up_proj")
                  .quant_method()
                  .empty());
}

TEST(HFModelLoaderTest, SameBitwidthHasLayerSpecificSmooth) {
  auto config = mixed_quant_config();
  auto& groups = config["quantization_config"]["config_groups"];
  groups.erase("experts_w4a8");
  groups["layer_zero"] = groups["dense_w8a8"];
  groups["layer_zero"]["targets"] = {"model.layers.0.self_attn.o_proj"};
  groups["layer_zero"]["weights"]["preserve_smooth"] = false;
  groups["dense_w8a8"]["targets"] = {"model.layers.1.self_attn.o_proj"};
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(config.dump()));
  QuantArgs args;
  ASSERT_TRUE(load_quant_cfg(reader, args));
  EXPECT_FALSE(
      args.for_module("model.layers.0.self_attn.o_proj").preserve_smooth());
  EXPECT_TRUE(
      args.for_module("model.layers.1.self_attn.o_proj").preserve_smooth());
}

TEST(HFModelLoaderDeathTest, ConflictingGroupsFailUnlessIgnored) {
  auto config = mixed_quant_config();
  auto& groups = config["quantization_config"]["config_groups"];
  groups["duplicate"] = groups["dense_w8a8"];
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(config.dump()));
  QuantArgs args;
  ASSERT_TRUE(load_quant_cfg(reader, args));
  EXPECT_TRUE(
      args.for_module("model.layers.3.self_attn.o_proj").preserve_smooth());
  groups["duplicate"]["weights"]["preserve_smooth"] = false;
  ASSERT_TRUE(reader.parse_text(config.dump()));
  ASSERT_TRUE(load_quant_cfg(reader, args));
  EXPECT_DEATH(args.for_module("model.layers.3.self_attn.o_proj"),
               "Conflicting");
  args.ignored_modules() = {"model.layers.3.self_attn.o_proj"};
  EXPECT_TRUE(args.for_module("model.layers.3.self_attn.o_proj")
                  .quant_method()
                  .empty());
}

TEST(HFModelLoaderTest, RejectMixedPrecisionMalformedRegex) {
  for (const std::string group : {"experts_w4a8", "dense_w8a8"}) {
    auto config = mixed_quant_config();
    config["quantization_config"]["config_groups"][group]["targets"] = {
        "re:*("};
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text(config.dump()));
    QuantArgs args;
    EXPECT_FALSE(load_quant_cfg(reader, args));
  }
}

}  // namespace xllm
