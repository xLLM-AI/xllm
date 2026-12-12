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
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/model/model_input_types.h"
#include "core/framework/model/model_params.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/linear_state_slot_table.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/layers/npu_torch/qwen3_5_gated_delta_net.h"

namespace xllm::layer {
namespace {

TEST(Qwen35SharedStateTest, PreservesPrefixAcrossPrefillAndDecodeBranches) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(42);
  const torch::Device device("npu:0");
  const auto options =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  ProcessGroup group(/*rank=*/0, /*world_size=*/1, device);
  ParallelArgs parallel_args{0, 1, nullptr};
  parallel_args.tp_group_ = &group;
  ModelArgs args;
  args.model_type("qwen3_5_text")
      .hidden_size(64)
      .n_layers(2)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(128)
      .rms_norm_eps(1e-6)
      .layer_types({"full_attention", "linear_attention"})
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4);
  Qwen3_5GatedDeltaNet layer(args, QuantArgs{}, parallel_args, options);
  auto weight = [&](torch::IntArrayRef shape) {
    return (torch::randn(shape, torch::kFloat32) * 0.02).to(options);
  };
  layer->load_state_dict(StateDict({
      {"in_proj_qkv.weight", weight({384, 64})},
      {"in_proj_z.weight", weight({128, 64})},
      {"in_proj_b.weight", weight({1, 64})},
      {"in_proj_a.weight", weight({1, 64})},
      {"out_proj.weight", weight({64, 128})},
      {"conv1d.weight", weight({384, 1, 4})},
      {"norm.weight", torch::ones({128}, options)},
      {"A_log", torch::zeros({1}, options.dtype(torch::kFloat32))},
      {"dt_bias", torch::ones({1}, options.dtype(torch::kFloat32))},
  }));

  KVCache reference(LinearAttentionKVCacheTensors{
      torch::zeros({8, 3, 384}, options),
      torch::zeros({8, 1, 128, 128}, options.dtype(torch::kFloat32))});
  reference.get_conv_cache()[1].fill_(0.03);
  reference.get_ssm_cache()[1].fill_(0.02);

  StaticKVLayoutSpec spec;
  spec.num_slots = 8;
  spec.num_slabs = 32;
  spec.full_row_bytes = 32768;
  spec.conv_row_bytes = 3 * 384 * 2;
  spec.ssm_row_bytes = 128 * 128 * 4;
  spec.dtype = torch::kBFloat16;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_layer_ids = {0};
  spec.linear_layer_ids = {1};
  const auto arena =
      std::make_shared<StaticKVTensorAllocator>(StaticKVLayout(spec), device);
  const auto layout =
      std::shared_ptr<const StaticKVLayout>(arena, &arena->layout());
  const auto slots = std::make_shared<LinearStateSlotTable>(
      spec.num_slots, layout->num_linear_groups(), device);
  // Every role occupies a different physical region, including the two
  // destinations that must never overwrite the immutable source checkpoint.
  slots->update({1, 70, 5, 2, 90, 7, 3, 300, 9});
  KVCacheCapacity capacity;
  capacity.n_blocks(8).block_size(128).num_linear_state_blocks(8);
  const KVCacheShape shape(capacity, args, /*world_size=*/1);
  KVCacheCreateOptions create_options;
  create_options.device(device)
      .dtype(torch::kBFloat16)
      .ssm_dtype(torch::kFloat32)
      .num_layers(2)
      .linear_layer_ids({1})
      .tensor_allocator(arena)
      .static_layout(layout)
      .linear_state_slot_table(slots);
  KVCache shared(shape, create_options, /*layer_id=*/1);
  shared.get_conv_cache()[70].copy_(reference.get_conv_cache()[1]);
  shared.get_ssm_cache()[5].copy_(reference.get_ssm_cache()[1]);
  shared.get_conv_cache()[90].fill_(7);
  shared.get_ssm_cache()[7].fill_(7);
  shared.get_conv_cache()[300].fill_(9);
  shared.get_ssm_cache()[9].fill_(9);

  for (const bool prefill : {true, false}) {
    const int32_t length = prefill ? 4 : 1;
    const int32_t read_slot = prefill ? 1 : 2;
    const int32_t write_slot = prefill ? 2 : 3;
    const int64_t conv_destination = prefill ? 90 : 300;
    const int64_t ssm_destination = prefill ? 7 : 9;
    AttentionMetadata metadata;

    metadata.use_query_layout(AttentionMetadata(
        AttentionHostInput{.q_cu_seq_lens = util::query_start_loc(
                               std::vector<int32_t>{length})},
        metadata.q_cu_seq_lens));
    metadata.q_seq_lens = torch::tensor({length}, options.dtype(torch::kInt32));
    metadata.q_cu_seq_lens =
        torch::tensor({0, length}, options.dtype(/*dtype=*/torch::kInt32));
    ModelParams params;
    params.meta.batch_forward_type =
        prefill ? BatchForwardType::PREFILL : BatchForwardType::DECODE;
    params.embedding.linear_state_ids = {write_slot};
    params.embedding.linear_state_read_ids = {read_slot};
    params.linear_state_validity_mask = {1};
    params.parallel.query_start_loc = {0, length};
    const torch::Tensor hidden = weight({length, 64});
    const torch::Tensor expected =
        layer->forward(hidden, metadata, reference, params);
    const torch::Tensor actual =
        layer->forward(hidden, metadata, shared, params);
    EXPECT_TRUE(torch::allclose(actual.cpu(), expected.cpu(), 1e-3, 1e-3));
    EXPECT_TRUE(torch::allclose(shared.get_conv_cache()[conv_destination].cpu(),
                                reference.get_conv_cache()[write_slot].cpu(),
                                1e-3,
                                1e-3));
    EXPECT_TRUE(torch::allclose(shared.get_ssm_cache()[ssm_destination].cpu(),
                                reference.get_ssm_cache()[write_slot].cpu(),
                                1e-3,
                                1e-3));
    EXPECT_TRUE(shared.get_conv_cache()[70].eq(0.03).all().item<bool>());
    EXPECT_TRUE(shared.get_ssm_cache()[5].eq(0.02).all().item<bool>());
  }
}

}  // namespace
}  // namespace xllm::layer
