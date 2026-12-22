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

#include "core/distributed_runtime/spawn_worker_protocol.h"

#include <gtest/gtest.h>

#include <limits>

namespace xllm::spawn_worker_protocol {
namespace {

TEST(SpawnWorkerProtocolTest, RejectsMalformedIntegers) {
  EXPECT_EQ(parse_int32(/*text=*/"2147483647"),
            std::numeric_limits<int32_t>::max());
  for (const char* text : {"1x", "", " 1", "2147483648"}) {
    EXPECT_FALSE(parse_int32(text)) << text;
  }
}

TEST(SpawnWorkerProtocolTest,
     SpeculativeDraftPrelaunchModeIndexMatchesArgumentCount) {
  EXPECT_EQ(kSpeculativeDraftPrelaunchModeArgumentIndex,
            kKvCacheDtypeArgumentIndex + 1);
  EXPECT_EQ(kArgumentCount, kSpeculativeDraftPrelaunchModeArgumentIndex + 1);
}

}  // namespace
}  // namespace xllm::spawn_worker_protocol
