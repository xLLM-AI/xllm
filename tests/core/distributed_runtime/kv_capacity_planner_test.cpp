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

#include "core/distributed_runtime/kv_capacity_planner.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "core/framework/model/model_args.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"

namespace xllm {
namespace {

constexpr int64_t kPageSize = 2 * 1024 * 1024;

class KVCapacityPlannerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    args_.n_layers(2).head_dim(128).n_heads(4).n_kv_heads(4);
    estimate_.block_size = 128;
    estimate_.cache_size_in_bytes = 64 * kPageSize;
    estimate_.max_seqs_per_batch = 2;
    estimate_.max_tokens_per_batch = 256;
  }

  ModelArgs args_;
  KVCacheEstimateOptions estimate_;
};

TEST_F(KVCapacityPlannerTest, RejectsGroupedTargetAndKPoolDraftBeforePool) {
  args_.model_type("glm5_next")
      .index_n_heads(1)
      .index_head_dim(16)
      .index_kpool(4)
      .index_kpool_compress(true);
  const auto draft = estimate_kv_cache_capacity(args_, estimate_);
  EXPECT_DEATH((void)VmmKVLayout(draft), "KPool");

  ModelArgs grouped;
  grouped.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 4, 128});
  EXPECT_DEATH(
      (void)VmmKVLayout(estimate_kv_cache_capacity(grouped, estimate_)),
      "grouped");
}

TEST_F(KVCapacityPlannerTest, RejectsUnsupportedStorageFormatsBeforePool) {
  estimate_.kv_cache_dtype = "fp8_e4m3";
  EXPECT_DEATH((void)VmmKVLayout(estimate_kv_cache_capacity(args_, estimate_)),
               "FP8");
  estimate_.kv_cache_dtype = "auto";
  estimate_.use_npu_nz_layout = true;
  args_.model_type("deepseek_v3")
      .enable_mla(true)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64);
  EXPECT_DEATH((void)VmmKVLayout(estimate_kv_cache_capacity(args_, estimate_)),
               "NPU NZ");
}

TEST_F(KVCapacityPlannerTest, ChecksPageAlignmentAfterCombiningDraft) {
  args_.n_kv_heads(3);
  auto target = estimate_kv_cache_capacity(args_, estimate_);
  VmmKVLayout layout(target);
  EXPECT_DEATH(layout.page_layout(kPageSize), "common block size");
  args_.n_layers(1).n_kv_heads(1);
  const auto draft = estimate_kv_cache_capacity(args_, estimate_);
  layout.append(VmmKVLayout(draft));
  EXPECT_EQ(layout.page_layout(kPageSize).block_capacity(/*budget=*/27), 64);
}

TEST_F(KVCapacityPlannerTest, OnlyPDRequiresEachTensorToDivideThePage) {
  args_.enable_mla(true).kv_lora_rank(384).qk_rope_head_dim(64);
  auto target = estimate_kv_cache_capacity(args_, estimate_);
  const VmmKVLayout layout(target);
  EXPECT_DEATH(layout.validate_pd_page_size(kPageSize),
               "tensor blocks must divide");
  EXPECT_EQ(layout.page_layout(kPageSize).block_capacity(/*budget=*/14), 128);
}

}  // namespace
}  // namespace xllm
