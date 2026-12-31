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

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/kv_cache_store_config_validation.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/runtime/options.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

TEST(KVCacheStoreConfigTest, DiffusionSkipsOnlyLanguageModelValidation) {
  ModelConfig model_config;
  model_config.model("pipeline-without-root-config");
  KVCacheConfig cache;
  KVCacheStoreConfig store;
  validate_kv_cache_store_config(ResolvedModel{}, model_config, cache, store);

  const ResolvedModel text_model{.model_type = "qwen3"};
  EXPECT_DEATH(
      validate_kv_cache_store_config(text_model, model_config, cache, store),
      "Failed to load model args");
  store.enable_fabric_host_kv(/*value=*/true);
  EXPECT_DEATH(validate_kv_cache_store_config(
                   ResolvedModel{}, model_config, cache, store),
               "host_blocks_factor");
}

TEST(SharedKVCacheConfigTest, IndexerCacheDtypeUsesInstanceOptions) {
  KVCacheConfig& cache_config = KVCacheConfig::get_instance();
  ModelConfig& model_config = ModelConfig::get_instance();
  const bool previous_shared = cache_config.enable_shared_kv_cache();
  const bool previous_vmm = cache_config.enable_vmm_kvcache();
  const std::string previous_dtype = cache_config.indexer_cache_dtype();
  const std::string previous_model_impl = model_config.model_impl();
  ScopeGuard restore([&] {
    cache_config.enable_shared_kv_cache(previous_shared)
        .enable_vmm_kvcache(previous_vmm)
        .indexer_cache_dtype(previous_dtype);
    model_config.model_impl(previous_model_impl);
  });
  cache_config.enable_shared_kv_cache(/*value=*/true)
      .enable_vmm_kvcache(/*value=*/false)
      .indexer_cache_dtype(/*value=*/"int8");
  model_config.model_impl(/*value=*/"native");

  ModelArgs args;
  args.model_type(/*value=*/"qwen3_5_text");
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  runtime::Options options;
  options.model_impl(/*value=*/"native")
      .task_type(/*value=*/"generate")
      .npu_kernel_backend(/*value=*/"TORCH")
      .host_blocks_factor(/*value=*/0.0)
      .indexer_cache_dtype(/*value=*/"auto");
  EXPECT_DEATH(validate_shared_kv_cache_config(args, options, parallel_args),
               "requires a Python NPU Torch decoder");
  options.model_impl(/*value=*/"python");
  validate_shared_kv_cache_config(args, options, parallel_args);
  EXPECT_EQ(cache_config.indexer_cache_dtype(), "int8");

  options.indexer_cache_dtype(/*value=*/"int8");
  cache_config.indexer_cache_dtype(/*value=*/"auto");
  EXPECT_DEATH(validate_shared_kv_cache_config(args, options, parallel_args),
               "unquantized ordinary Full and GDN caches");
}

}  // namespace
}  // namespace xllm
