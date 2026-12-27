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

#include <google/protobuf/descriptor.h>
#include <gtest/gtest.h>

#include "xllm/core/common/native_library.h"

namespace xllm_omni {
namespace {

// Look up both services through the host pool. Linking the generated Omni
// classes here would register them before the test can load the module.
TEST(OmniServiceLoadTest, RegistersDiffusionProtocolsOnlyWhenLoaded) {
  const auto* pool = google::protobuf::DescriptorPool::generated_pool();
  const auto* host = pool->FindServiceByName("xllm.proto.XllmAPIService");
  ASSERT_NE(host, nullptr);
  const auto* chat = host->FindMethodByName("ChatCompletionsHttp");
  ASSERT_NE(chat, nullptr);
  constexpr const char* kOmniSchemas[] = {"dit.proto",
                                          "cache_dit.proto",
                                          "image_generation.proto",
                                          "video_generation.proto",
                                          "xllm_omni_service.proto"};
  for (const auto* name : kOmniSchemas) {
    EXPECT_EQ(pool->FindFileByName(name), nullptr) << name;
  }

  ASSERT_NE(xllm::load_bundled_native_library("libxllm_omni.so"), nullptr);
  for (const auto* name : kOmniSchemas) {
    EXPECT_NE(pool->FindFileByName(name), nullptr) << name;
  }
  EXPECT_NE(pool->FindMethodByName("xllm.proto.DiTWorker.ExecuteDITModel"),
            nullptr);
  EXPECT_NE(pool->FindMethodByName("xllm.proto.DiTCollective.Checkpoint"),
            nullptr);
  EXPECT_EQ(
      pool->FindMethodByName("xllm.proto.DistributeWorker.ExecuteDITModel"),
      nullptr);
  EXPECT_EQ(pool->FindMethodByName("xllm.proto.Collective.Checkpoint"),
            nullptr);
  const auto* omni = pool->FindServiceByName("xllm.proto.XllmOmniAPIService");
  ASSERT_NE(omni, nullptr);
  EXPECT_EQ(pool->FindServiceByName(host->full_name()), host);
  EXPECT_EQ(omni->FindMethodByName("ChatCompletionsHttp"), nullptr);
  for (const char* name : {"ImageGeneration", "VideoGeneration"}) {
    EXPECT_EQ(host->FindMethodByName(name), nullptr);
    EXPECT_NE(omni->FindMethodByName(name), nullptr);
  }
  for (const char* name : {"ImageGenerationHttp",
                           "VideoGenerationHttp",
                           "AsyncVideoGenerationHttp"}) {
    EXPECT_EQ(host->FindMethodByName(name), nullptr);
    const auto* method = omni->FindMethodByName(name);
    ASSERT_NE(method, nullptr);
    EXPECT_EQ(method->input_type(), chat->input_type());
    EXPECT_EQ(method->output_type(), chat->output_type());
  }
}

}  // namespace
}  // namespace xllm_omni
