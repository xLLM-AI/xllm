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

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/util/json_reader.h"

namespace xllm {
namespace {

TEST(NativeFP8ConfigTest, XqaPageSizeConstraintIsCudaOnly) {
  KVCacheConfig config;
  config.kv_cache_dtype("fp8_e4m3");
  for (const int32_t size : {16, 32, 64, 128}) {
    config.block_size(size);
    EXPECT_NO_FATAL_FAILURE(config.validate());
  }
  for (const int32_t size : {0, -1}) {
    config.block_size(size);
    EXPECT_DEATH(config.validate(), "block_size must be positive");
  }
  for (const int32_t size : {8, 256}) {
    config.block_size(size);
#if defined(USE_CUDA)
    EXPECT_DEATH(config.validate(), "FP8 XQA requires block_size");
#else
    EXPECT_NO_FATAL_FAILURE(config.validate());
#endif
  }
}

TEST(NativeFP8ConfigTest, PageSizeRestrictionDoesNotAffectOtherFormats) {
  KVCacheConfig config;
  config.block_size(/*value=*/256);
  for (const std::string& dtype : {"auto", "int8"}) {
    config.kv_cache_dtype(dtype);
    EXPECT_NO_FATAL_FAILURE(config.validate());
  }
}

TEST(KVCacheFormatConfigTest, RejectsUnsupportedFormats) {
  for (const std::string& dtype :
       {"fp8_e5m2", "fp8", "fp8_e4m3fn", "float16", "INT8", "int_8", ""}) {
    SCOPED_TRACE(dtype);
    KVCacheConfig config;
    config.kv_cache_dtype(dtype);
    EXPECT_DEATH(config.validate(), "Unsupported kv_cache_dtype");
  }
}

TEST(KVCacheFormatConfigTest, RejectsUnsupportedCommandLineFormat) {
  google::FlagSaver restore_flags;
  char program[] = "native_fp8_config_test";
  char argument[] = "--kv_cache_dtype=fp8_e5m2";
  char* arguments[] = {program, argument, nullptr};
  char** argv = arguments;
  int argc = 2;
  google::ParseCommandLineFlags(&argc, &argv, /*remove_flags=*/true);
  KVCacheConfig config;
  EXPECT_DEATH(config.initialize(ParallelConfig()),
               "Unsupported kv_cache_dtype.*fp8_e5m2");
}

TEST(KVCacheFormatConfigTest, RejectsUnsupportedJsonFormat) {
  google::FlagSaver restore_flags;
  JsonReader json;
  ASSERT_TRUE(json.parse_text(R"({"kv_cache_dtype":"fp8_e5m2"})"));
  KVCacheConfig config;
  config.from_json(json);
  EXPECT_EQ(config.kv_cache_dtype(), "fp8_e5m2");
  EXPECT_DEATH(config.validate(), "Unsupported kv_cache_dtype.*fp8_e5m2");
}

}  // namespace
}  // namespace xllm
