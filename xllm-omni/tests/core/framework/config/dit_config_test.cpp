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

#include "xllm-omni/core/framework/config/dit_config.h"

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

#include "xllm/core/util/json_reader.h"

namespace xllm_omni {
namespace {

xllm::JsonReader parse_json_string(std::string_view config_json) {
  xllm::JsonReader reader;
  EXPECT_TRUE(reader.parse_text(std::string(config_json)));
  return reader;
}

TEST(DiTConfigTest, SerializesCanonicalVideoDecodePrecision) {
  google::FlagSaver flag_saver;
  DiTConfig config;
  config.from_flags();
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");

  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("dit_vae_decode_dtype"));

  config.from_json(parse_json_string(R"({"dit_vae_decode_dtype":"bf16"})"));
  config.append_config_json(serialized);
  EXPECT_EQ(serialized.at("dit_vae_decode_dtype"), "bf16");
}

TEST(DiTConfigTest, CommandLineOverridesCanonicalVideoDecodeJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp32");
  DiTConfig config;
  config.from_flags();
  config.from_json(parse_json_string(R"({"dit_vae_decode_dtype":"bf16"})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
}

TEST(DiTConfigTest, RejectsInvalidVideoDecodeJsonTypes) {
  DiTConfig config;
  for (const char* value : {"null", "{}", "[]", "false", "16"}) {
    const auto json = parse_json_string(
        std::string(R"({"dit_vae_decode_dtype":)") + value + "}");
    EXPECT_DEATH(config.from_json(json),
                 "dit_vae_decode_dtype must be a JSON string");
  }
}

TEST(DiTConfigTest, RejectsFp16WithDecoderPartition) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp16");
  google::SetCommandLineOption("dit_minimax_h3_vae_decoder_partition", "true");
  DiTConfig config;
  EXPECT_DEATH(config.initialize(), "dit_minimax_h3_vae_decoder_partition");
}

}  // namespace
}  // namespace xllm_omni
