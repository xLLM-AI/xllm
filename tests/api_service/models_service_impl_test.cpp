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

#include <gtest/gtest.h>

#include <string>

#include "api_service/openai_json.h"

namespace xllm {
namespace {

TEST(ModelsServiceImplTest, OpenAIModelCardIncludesLoadedConfiguration) {
  proto::ModelListResponse response;
  auto* model = response.add_data();
  model->set_id("alias");
  model->set_owned_by("xllm");
  model->set_root("/models/weights");
  model->set_max_model_len(8192);
  const auto json = api_service::openai_models_json(response);
  const auto& card = json["data"][0];
  EXPECT_EQ(card["id"], "alias");
  EXPECT_EQ(card["owned_by"], "xllm");
  EXPECT_EQ(card["root"], "/models/weights");
  EXPECT_EQ(card["max_model_len"], 8192);
  EXPECT_TRUE(card["parent"].is_null());
  ASSERT_EQ(card["permission"].size(), 1);
  const auto& permission = card["permission"][0];
  EXPECT_EQ(permission["object"], "model_permission");
  EXPECT_TRUE(permission["id"].get<std::string>().starts_with("modelperm-"));
  EXPECT_EQ(permission["created"], card["created"]);
  EXPECT_EQ(permission["organization"], "*");
  EXPECT_TRUE(permission["group"].is_null());
}

TEST(ModelsServiceImplTest, UnknownModelMetadataIsNull) {
  proto::ModelListResponse response;
  response.add_data();
  const auto card = api_service::openai_models_json(response)["data"][0];
  EXPECT_TRUE(card["root"].is_null());
  EXPECT_TRUE(card["max_model_len"].is_null());
}

}  // namespace
}  // namespace xllm
