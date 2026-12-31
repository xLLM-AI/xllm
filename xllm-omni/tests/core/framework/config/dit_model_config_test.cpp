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

#include "xllm-omni/core/framework/config/dit_model_config.h"

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>

#include "xllm-omni/core/framework/config/config_utils.h"
#include "xllm-omni/core/framework/config/dit_parallel_config.h"
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm/core/util/json_reader.h"
#include "xllm/core/util/scope_guard.h"

namespace xllm_omni {
namespace {

xllm::JsonReader parse_json_string(std::string_view config_json) {
  xllm::JsonReader reader;
  EXPECT_TRUE(reader.parse_text(std::string(config_json)));
  return reader;
}

TEST(DiTStartupConfigTest, RoundTripsFlatJsonAcrossOptionGroups) {
  // Restore the gflags before reloading the shared configurations.
  xllm::ScopeGuard restore([] { config::initialize(std::nullopt); });
  google::FlagSaver flag_saver;
  config::initialize(std::nullopt);
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config::append_config_json(serialized);
  EXPECT_TRUE(serialized.empty());

  const nlohmann::json input = {{"dit_generation_image_area_max", 1048576},
                                {"tp_size", 2},
                                {"dit_video_encoder_device", "shared"},
                                {"dit_video_encoder_parallel", "fold"},
                                {"dit_laser_attention_enabled", true},
                                {"dit_vae_decode_dtype", "fp16"},
                                {"dit_minimax_h3_task_type", "ref2va"},
                                {"dit_minimax_h3_rainfusion_enabled", true},
                                {"enable_cache_dit", true}};
  config::initialize(parse_json_string(input.dump()));
  const auto& model_config = DiTModelConfig::get_instance();
  EXPECT_EQ(DiTParallelConfig::get_instance().tp_size(), 2);
  EXPECT_EQ(model_config.minimax_h3_config.task_type(), "ref2va");
  EXPECT_TRUE(model_config.minimax_h3_config.enable_rainfusion());
  EXPECT_EQ(DiTVideoConfig::get_instance().encoder_group_size(/*world=*/8,
                                                              /*text_tp=*/2),
            8);
  config::append_config_json(serialized);
  EXPECT_EQ(nlohmann::json(serialized), input);
}

TEST(DiTModelConfigTest, MiniMaxH3FlagsOverrideFlatJsonKeys) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_minimax_h3_rainfusion_wide", "false");
  DiTModelConfig model_config;
  model_config.from_flags();
  model_config.from_json(parse_json_string(R"({
    "dit_minimax_h3_rainfusion_wide": true,
    "dit_minimax_h3_vae_decoder_partition": true
  })"));
  EXPECT_FALSE(model_config.minimax_h3_config.rainfusion_wide());
  EXPECT_TRUE(model_config.minimax_h3_config.vae_decoder_partition());
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  model_config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("dit_minimax_h3_rainfusion_wide"));
  EXPECT_EQ(serialized.at("dit_minimax_h3_vae_decoder_partition"), true);
}

TEST(DiTParallelConfigTest, ExplicitDefaultTensorParallelSizeOverridesJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("tp_size", "1");
  DiTParallelConfig config;
  config.from_flags();
  config.from_json(parse_json_string(R"({"tp_size":4,"sp_size":2})"));
  EXPECT_EQ(config.tp_size(), 1);
  EXPECT_EQ(config.sp_size(), 2);
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("tp_size"));
  EXPECT_EQ(serialized.at("sp_size"), 2);
}

TEST(DiTVaeConfigTest, SerializesCanonicalVideoDecodePrecision) {
  google::FlagSaver flag_saver;
  DiTVaeConfig config;
  config.from_flags();
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");

  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("dit_vae_decode_dtype"));

  config.from_json(parse_json_string(R"({"dit_vae_decode_dtype":"bf16"})"));
  config.append_config_json(serialized);
  EXPECT_EQ(serialized.at("dit_vae_decode_dtype"), "bf16");
}

TEST(DiTVaeConfigTest, CommandLineOverridesCanonicalVideoDecodeJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp32");
  DiTVaeConfig config;
  config.from_flags();
  config.from_json(parse_json_string(R"({"dit_vae_decode_dtype":"bf16"})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
}

TEST(DiTVaeConfigTest, RejectsInvalidVideoDecodeJsonTypes) {
  DiTVaeConfig config;
  for (const char* value : {"null", "{}", "[]", "false", "16"}) {
    const auto json = parse_json_string(
        std::string(R"({"dit_vae_decode_dtype":)") + value + "}");
    EXPECT_DEATH(config.from_json(json),
                 "dit_vae_decode_dtype must be a JSON string");
  }
}

TEST(DiTModelConfigTest, RejectsWideRainFusionForRef2VA) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_minimax_h3_task_type", "ref2va");
  google::SetCommandLineOption("dit_minimax_h3_rainfusion_enabled", "true");
  google::SetCommandLineOption("dit_minimax_h3_rainfusion_wide", "true");
  DiTModelConfig config;
  config.from_flags();
  EXPECT_DEATH(config.validate(), "requires enabled T2VA RainFusion");
}

TEST(DiTStartupConfigTest, RejectsFp16WithDecoderPartition) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp16");
  google::SetCommandLineOption("dit_minimax_h3_vae_decoder_partition", "true");
  EXPECT_DEATH(config::initialize(std::nullopt),
               "dit_minimax_h3_vae_decoder_partition");
}

}  // namespace
}  // namespace xllm_omni
