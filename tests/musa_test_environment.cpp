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
#include <torch_musa/csrc/core/MUSAHooksInterface.h>

namespace {

class MusaTestEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    c10::register_privateuse1_backend(/*backend_name=*/"musa");
    at::detail::getMUSAHooks();
  }
};

::testing::Environment* const kMusaTestEnvironment =
    ::testing::AddGlobalTestEnvironment(new MusaTestEnvironment);

}  // namespace
