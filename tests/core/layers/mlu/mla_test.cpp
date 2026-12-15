/* Copyright 2025-2026 The xLLM Authors.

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

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/seq_lens.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/quantization/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/mlu/deepseek_v2_attention.h"
#include "layers/mlu/tests_utils.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {
namespace layer {

class DeepseekMLATest : public ::testing::Test {
 protected:
  void SetUp() override {
    torch::Device torch_device(Platform::type_torch(), /*index=*/0);
    Device device(torch_device);
    device.set_seed();

    KVCacheConfig::get_instance().block_size(/*value=*/1);
    model_args_.q_lora_rank() = 1536;
    model_args_.kv_lora_rank() = 512;
    model_args_.qk_nope_head_dim() = 128;
    model_args_.qk_rope_head_dim() = 64;
    model_args_.v_head_dim() = 128;
    model_args_.hidden_size() = 7168;
    model_args_.n_heads() = 128;
    model_args_.max_position_embeddings() = 163840;
    model_args_.rope_theta() = 10000;
    model_args_.rms_norm_eps() = 1e-06;

    model_args_.rope_scaling_original_max_position_embeddings() = 4096;
    model_args_.rope_scaling_factor() = 40;
    model_args_.rope_extrapolation_factor() = 1.;
    model_args_.rope_scaling_attn_factor() = 1.;
    model_args_.rope_scaling_beta_fast() = 32;
    model_args_.rope_scaling_beta_slow() = 1;
    model_args_.rope_scaling_mscale() = 1.;
    model_args_.rope_scaling_mscale_all_dim() = 1.;
    model_args_.rope_scaling_rope_type() = "deepseek_yarn";

    model_args_.index_head_dim() = 128;
    model_args_.index_n_heads() = 64;
    model_args_.index_topk() = 2048;
    model_args_.enable_mla() = true;

    quant_args_ = test::create_default_quant_args();
    options_ = torch::TensorOptions()
                   .dtype(/*dtype=*/torch::kBFloat16)
                   .device(torch_device);
    parallel_args_ = test::create_default_parallel_args(mock_process_group_);
    init_test_weights();
  }

  void init_test_weights() {
    int64_t q_lora_rank = model_args_.q_lora_rank();
    int64_t kv_lora_rank = model_args_.kv_lora_rank();
    int64_t qk_nope_head_dim = model_args_.qk_nope_head_dim();
    int64_t qk_rope_head_dim = model_args_.qk_rope_head_dim();
    int64_t index_n_heads = model_args_.index_n_heads();
    int64_t index_head_dim = model_args_.index_head_dim();
    int64_t v_head_dim = model_args_.v_head_dim();
    int64_t hidden_size = model_args_.hidden_size();
    int64_t num_heads = model_args_.n_heads();
    int64_t qk_head_dim = qk_nope_head_dim + qk_rope_head_dim;
    std::unordered_map<std::string, std::vector<int64_t>> qweight_map = {
        {"model.layers.0.self_attn.o_proj.qweight",
         {hidden_size, num_heads * v_head_dim}},
        {"model.layers.0.self_attn.q_b_proj.qweight",
         {num_heads * qk_head_dim, q_lora_rank}},
    };
    std::unordered_map<std::string, std::vector<int64_t>> scale_map = {
        {"model.layers.0.self_attn.o_proj.per_channel_scale", {hidden_size}},
        {"model.layers.0.self_attn.q_b_proj.per_channel_scale",
         {num_heads * qk_head_dim}},
        {"model.layers.0.self_attn.o_proj.smooth", {num_heads * v_head_dim}},
        {"model.layers.0.self_attn.q_b_proj.smooth", {q_lora_rank}},
    };
    std::unordered_map<std::string, std::vector<int64_t>> weight_map = {
        {"model.layers.0.self_attn.indexer.k_norm.bias", {index_head_dim}},
        {"model.layers.0.self_attn.indexer.k_norm.weight", {index_head_dim}},
        {"model.layers.0.self_attn.kv_a_layernorm.weight", {kv_lora_rank}},
        {"model.layers.0.self_attn.q_a_layernorm.weight", {q_lora_rank}},
        {"model.layers.0.self_attn.indexer.weights_proj.weight",
         {index_n_heads, hidden_size}},
        {"model.layers.0.self_attn.indexer.wk.weight",
         {index_head_dim, hidden_size}},
        {"model.layers.0.self_attn.indexer.wq_b.weight",
         {index_n_heads * index_head_dim, q_lora_rank}},
        {"model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
         {kv_lora_rank + qk_rope_head_dim, hidden_size}},
        {"model.layers.0.self_attn.kv_b_proj.weight",
         {num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank}},
        {"model.layers.0.self_attn.q_a_proj.weight",
         {q_lora_rank, hidden_size}},
    };

    auto float_option = options_.dtype(torch::kFloat32);
    for (auto& [key, shape] : qweight_map) {
      auto tensor =
          test::seeded_tensor(key, shape, torch::kInt8, options_.device());
      weight_dict_[key] = tensor;
    }
    for (auto& [key, shape] : scale_map) {
      auto tensor =
          test::seeded_tensor(key, shape, torch::kFloat32, options_.device()) *
              0.01f +
          0.03f;
      weight_dict_[key] = tensor;
    }
    for (auto& [key, shape] : weight_map) {
      auto tensor =
          test::seeded_tensor(key, shape, torch::kBFloat16, options_.device()) *
              0.01f +
          0.02f;
      weight_dict_[key] = tensor;
    }
  }

  torch::Tensor run_attention(const std::string& key,
                              int64_t batch_size,
                              int64_t query_len,
                              bool is_prefill) {
    const int64_t num_tokens = batch_size * query_len;
    const auto device = options_.device();
    auto hidden = test::seeded_tensor(key + ".hidden_states",
                                      {num_tokens, model_args_.hidden_size()},
                                      /*dtype=*/torch::kBFloat16,
                                      device) *
                  0.02f;
    const auto indices = options_.dtype(/*dtype=*/torch::kInt32);
    auto positions = torch::arange(query_len, indices).repeat({batch_size});
    auto cache = [&](const std::string& name, int64_t head_dim) {
      return test::seeded_tensor(key + name,
                                 {100, 1, 1, head_dim},
                                 /*dtype=*/torch::kBFloat16,
                                 device) *
             0.01f;
    };
    KVCache kv_cache(IndexedKVCacheTensors{
        KVCacheTensors{
            cache(/*name=*/".k_cache",
                  model_args_.qk_rope_head_dim() + model_args_.kv_lora_rank()),
            torch::Tensor()},
        cache(/*name=*/".index_cache", model_args_.index_head_dim())});

    DeepseekV2Attention attention(
        ModelContext(parallel_args_, model_args_, quant_args_, options_));
    const std::string prefix = "model.layers.0.self_attn.";
    StateDict state_dict(weight_dict_, prefix);
    attention->load_state_dict(state_dict.get_dict_with_prefix(prefix));

    AttentionMetadata metadata;
    metadata.q_cu_seq_lens =
        torch::arange(/*start=*/0, num_tokens + 1, query_len, indices);
    metadata.kv_cu_seq_lens = metadata.q_cu_seq_lens;
    metadata.kv_seq_lens = torch::full({batch_size}, query_len, indices);
    metadata.slot_mapping = torch::arange(/*start=*/1, num_tokens + 1, indices);
    metadata.block_table = metadata.slot_mapping.view({batch_size, query_len});
    metadata.q_cu_seq_lens_host_ = util::query_start_loc<int64_t>(
        std::vector<int32_t>(batch_size, query_len));
    metadata.max_seq_len = model_args_.max_position_embeddings();
    metadata.total_kv_len = num_tokens;
    metadata.compute_dtype = "half";
    metadata.use_ragged_kv_ = is_prefill;
    auto output = attention(positions, hidden, metadata, kv_cache).output;
    xllm::Device(device).synchronize_default_stream();
    return output;
  }

  ModelArgs model_args_;
  QuantArgs quant_args_;
  ParallelArgs parallel_args_{0, 1, nullptr};
  torch::TensorOptions options_;

  // Helper to create a mock ProcessGroup for testing
  std::unique_ptr<xllm::ProcessGroup> mock_process_group_;

  std::unordered_map<std::string, torch::Tensor> weight_dict_;
};

TEST_F(DeepseekMLATest, PrefillTestRandomInput) {
  auto output = run_attention(
      /*key=*/"mla.prefill",
      /*batch_size=*/2,
      /*query_len=*/5,
      /*is_prefill=*/true);
  std::vector<float> results = {-7.25,
                                -8.1875,
                                2.5625,
                                -4.5625,
                                -1.2656,
                                -7.3125,
                                -6.4375,
                                7.9375,
                                -3.8906,
                                5.1875};
  auto slice_output =
      output.flatten().slice(0, 0, 10).to(torch::kFloat32).cpu();
  auto expected =
      torch::tensor(results, torch::TensorOptions().dtype(torch::kFloat32));
  ASSERT_TRUE(torch::allclose(slice_output, expected, 1e-3, 1e-4))
      << "Prefill expected values mismatch. actual=" << slice_output
      << ", expected=" << expected;
}

TEST_F(DeepseekMLATest, SingleTokenDecodeMatchesPrefill) {
  for (int64_t batch_size : {1, 2, 4, 8}) {
    auto key = "mla.batch." + std::to_string(batch_size);
    auto prefill =
        run_attention(key, batch_size, /*query_len=*/1, /*is_prefill=*/true);
    auto decode =
        run_attention(key, batch_size, /*query_len=*/1, /*is_prefill=*/false);
    test::verify_tensor_close(decode, prefill);
  }
}

TEST_F(DeepseekMLATest, DefaultRopePrefillTest) {
  model_args_.rope_scaling_rope_type() = "default";
  auto output = run_attention(/*key=*/"mla.default_rope",
                              /*batch_size=*/2,
                              /*query_len=*/3,
                              /*is_prefill=*/true);
  EXPECT_TRUE(output.sizes().equals({6, model_args_.hidden_size()}));
}

}  // namespace layer
}  // namespace xllm
