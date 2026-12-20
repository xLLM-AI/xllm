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

#include <Mooncake/mooncake-store/include/etcd_helper.h>
#include <dlfcn.h>
#include <gtest/gtest.h>

namespace {

TEST(MooncakeEtcdLoaderTest, LoadsGoOnlyOnFirstEtcdCall) {
  constexpr int kFlags = RTLD_NOLOAD | RTLD_NOW;
  ASSERT_EQ(dlopen("libetcd_wrapper.so", kFlags), nullptr);

  // An empty endpoint reaches the Go client without needing an etcd server.
  EXPECT_EQ(mooncake::EtcdHelper::ConnectToEtcdStoreClient(""),
            mooncake::ErrorCode::ETCD_OPERATION_ERROR);
  void* handle = dlopen("libetcd_wrapper.so", kFlags);
  ASSERT_NE(handle, nullptr);
  dlclose(handle);
}

}  // namespace
