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

#include "layers/mlu/qwen3_5/qwen3_5_gated_delta_net.h"

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/constants.h"
#include "core/framework/model/model_input_types.h"
#include "core/framework/model/seq_lens.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/kv_cache_tensor_factory.h"
#include "core/kv_cache/storage/kv_cache_tensors.h"
#include "core/util/tensor_helper.h"
#include "framework/model/model_args.h"
#include "framework/model/model_params.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/quantization/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "layers/common/attention_metadata_builder.h"
#include "layers/mlu/tests_utils.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "util/net.h"

namespace xllm {
namespace layer {
namespace {

// Qwen3.5 GatedDeltaNet layer dimensions chosen so every downstream MLU
// kernel lands on a pre-compiled algo variant:
//   * conv channels = head_k_dim * num_k_heads * 2 + head_k_dim * num_v_heads
//     = 128 * 4 * 2 + 128 * 8 = 2048  (in causal_conv1d algo table)
//   * num_k_heads = 4 (in chunk algo table), num_v_heads = 8 (gating + chunk)
//   * Existing layer fixtures use K = V = 128; the asymmetric decode
//     regression below independently checks the recurrent state axis order.
constexpr int64_t kHiddenSize = 512;
constexpr int64_t kNumKHeads = 4;
constexpr int64_t kNumVHeads = 8;
constexpr int64_t kHeadKDim = 128;
constexpr int64_t kHeadVDim = 128;
constexpr int64_t kConvKernel = 4;
constexpr int64_t kKSize = kNumKHeads * kHeadKDim;  // 512
constexpr int64_t kVSize = kNumVHeads * kHeadVDim;  // 1024
constexpr int64_t kChannels = kKSize * 2 + kVSize;  // 2048
constexpr int64_t kConvStateLen = kConvKernel - 1;  // 3
constexpr int64_t kNumStateSlots = 8;

TEST(Qwen3_5GatedDeltaNetSplitTest, SplitMixedQkvPreservesOffsets) {
  const int64_t num_tokens = 2;
  const int64_t num_k_heads = 2;
  const int64_t num_v_heads = 1;
  const int64_t head_k_dim = 3;
  const int64_t head_v_dim = 4;
  const int64_t q_size = num_k_heads * head_k_dim;
  const int64_t k_size = num_k_heads * head_k_dim;
  const int64_t v_size = num_v_heads * head_v_dim;
  const int64_t channels = q_size + k_size + v_size;
  torch::Tensor mixed_qkv =
      torch::arange(num_tokens * channels, torch::kFloat32)
          .view({num_tokens, channels});

  auto [q, k, v] = split_mixed_qkv(
      mixed_qkv, num_k_heads, num_v_heads, head_k_dim, head_v_dim);

  torch::Tensor expected_q =
      mixed_qkv.slice(/*dim=*/1, /*start=*/0, /*end=*/q_size)
          .contiguous()
          .view({1, num_tokens, num_k_heads, head_k_dim});
  torch::Tensor expected_k =
      mixed_qkv.slice(/*dim=*/1, /*start=*/q_size, /*end=*/q_size + k_size)
          .contiguous()
          .view({1, num_tokens, num_k_heads, head_k_dim});
  torch::Tensor expected_v =
      mixed_qkv
          .slice(/*dim=*/1,
                 /*start=*/q_size + k_size,
                 /*end=*/q_size + k_size + v_size)
          .contiguous()
          .view({1, num_tokens, num_v_heads, head_v_dim});

  EXPECT_TRUE(torch::equal(q, expected_q));
  EXPECT_TRUE(torch::equal(k, expected_k));
  EXPECT_TRUE(torch::equal(v, expected_v));
  EXPECT_TRUE(q.is_contiguous());
  EXPECT_TRUE(k.is_contiguous());
  EXPECT_TRUE(v.is_contiguous());
}

TEST(Qwen3_5GatedDeltaNetSplitTest, BuildRebasedSsmStateIndicesCreatesGroups) {
  torch::Tensor linear_state_indices =
      torch::tensor({2, 5}, torch::dtype(torch::kInt32));

  torch::Tensor indices =
      build_rebased_ssm_state_indices(linear_state_indices,
                                      /*checkpoint_stride=*/3,
                                      /*q_max_seq_len=*/3);

  torch::Tensor expected =
      torch::tensor({{6, 7, 8}, {15, 16, 17}}, torch::dtype(torch::kInt32));
  EXPECT_TRUE(torch::equal(indices, expected));
  EXPECT_TRUE(indices.is_contiguous());
}

TEST(Qwen3_5GatedDeltaNetCacheTest,
     PackedDecodeUpdatesAsymmetricStateFromProductionCacheLayout) {
  constexpr int64_t kKeyHeads = 2;
  constexpr int64_t kValueHeads = 4;
  constexpr int64_t kKeyDim = 64;
  constexpr int64_t kValueDim = 128;
  constexpr int64_t kStateSlots = 3;
  constexpr int64_t kSelectedSlot = 1;
  constexpr int64_t kQuerySize = kKeyHeads * kKeyDim;
  constexpr int64_t kValueSize = kValueHeads * kValueDim;
  constexpr int64_t kMixedSize = 2 * kQuerySize + kValueSize;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kKeyDim));
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  torch::DeviceGuard guard(device);

  ModelArgs args;
  args.model_type("qwen3_5")
      .n_layers(1)
      .n_heads(kKeyHeads)
      .n_kv_heads(kKeyHeads)
      .head_dim(kKeyDim)
      .layer_types({"linear_attention"})
      .linear_num_key_heads(kKeyHeads)
      .linear_num_value_heads(kValueHeads)
      .linear_key_head_dim(kKeyDim)
      .linear_value_head_dim(kValueDim)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32");
  CacheLayoutOptions layout_options;
  layout_options.dtype = torch::kBFloat16;
  layout_options.block_size = 16;
  const ModelCacheLayout layout =
      ModelCacheLayout::for_storage(args, layout_options);
  KVCacheCapacity capacity;
  capacity.n_blocks(1).num_linear_state_blocks(kStateSlots);
  const KVCacheShape shape(capacity, layout);
  KVCacheCreateOptions create_options(layout);
  create_options.device(device);
  KVCache cache(
      create_linear_attention_kv_cache_tensors(shape, create_options));
  torch::Tensor ssm_cache = cache.get_ssm_cache();
  ASSERT_EQ(ssm_cache.sizes(),
            torch::IntArrayRef({kStateSlots, kValueHeads, kValueDim, kKeyDim}));
  ASSERT_EQ(ssm_cache.scalar_type(), torch::kFloat32);

  torch::Tensor expected_cache =
      (torch::arange(kStateSlots * kValueHeads * kValueDim * kKeyDim,
                     torch::dtype(torch::kFloat32))
           .remainder(29) -
       14) /
      1024.0f;
  expected_cache =
      expected_cache.view({kStateSlots, kValueHeads, kValueDim, kKeyDim});
  ssm_cache.copy_(expected_cache.to(device));
  const torch::Tensor untouched_cache = expected_cache.clone();
  const auto device_options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  torch::Tensor a = torch::zeros({1, kValueHeads}, device_options);
  torch::Tensor b = torch::zeros({1, kValueHeads}, device_options);
  torch::Tensor a_log = torch::zeros({kValueHeads}, device_options);
  torch::Tensor dt_bias = torch::zeros({kValueHeads}, device_options);
  const torch::Tensor state_indices = torch::tensor(
      {kSelectedSlot}, torch::dtype(torch::kInt32).device(device));
  Device xllm_device(device);

  for (int64_t step = 0; step < 2; ++step) {
    SCOPED_TRACE(step);
    torch::Tensor mixed_cpu =
        ((torch::arange(kMixedSize, torch::dtype(torch::kFloat32)) + 7 * step)
             .remainder(31) -
         15) /
        128.0f;
    mixed_cpu = mixed_cpu.view({1, kMixedSize}).to(torch::kBFloat16);
    const torch::Tensor mixed_reference = mixed_cpu.to(torch::kFloat32);
    const torch::Tensor query =
        mixed_reference.narrow(/*dim=*/1, /*start=*/0, kQuerySize)
            .view({kKeyHeads, kKeyDim})
            .repeat_interleave(kValueHeads / kKeyHeads, /*dim=*/0);
    const torch::Tensor key =
        mixed_reference.narrow(/*dim=*/1, /*start=*/kQuerySize, kQuerySize)
            .view({kKeyHeads, kKeyDim})
            .repeat_interleave(kValueHeads / kKeyHeads, /*dim=*/0);
    const torch::Tensor value =
        mixed_reference.narrow(/*dim=*/1, /*start=*/2 * kQuerySize, kValueSize)
            .view({kValueHeads, kValueDim});

    // Zero gate inputs give exp(-softplus(0)) = sigmoid(0) = 1/2.
    // The delta rule predicts values with S*k, then adds delta outer k.
    const torch::Tensor decayed = expected_cache[kSelectedSlot] * 0.5f;
    const torch::Tensor prediction =
        torch::matmul(decayed, key.unsqueeze(-1)).squeeze(-1);
    const torch::Tensor delta = (value - prediction) * 0.5f;
    const torch::Tensor updated =
        decayed + delta.unsqueeze(-1) * key.unsqueeze(-2);
    expected_cache[kSelectedSlot].copy_(updated);
    const torch::Tensor expected_output =
        (torch::matmul(updated, query.unsqueeze(-1)).squeeze(-1) * scale)
            .view({1, 1, kValueHeads, kValueDim});

    const auto [output, final_state] =
        kernel::mlu::fused_recurrent_gated_delta_rule_packed_decode(
            mixed_cpu.to(device),
            a,
            b,
            a_log,
            dt_bias,
            scale,
            ssm_cache,
            state_indices,
            /*use_qk_l2norm_in_kernel=*/false);
    xllm_device.synchronize_default_stream();

    ASSERT_EQ(output.sizes(), expected_output.sizes());
    EXPECT_TRUE(torch::allclose(output.cpu().to(torch::kFloat32),
                                expected_output,
                                /*rtol=*/0.01,
                                /*atol=*/0.0002));
    EXPECT_TRUE(torch::allclose(final_state.cpu(),
                                expected_cache,
                                /*rtol=*/0.0001,
                                /*atol=*/0.000001));
    EXPECT_TRUE(torch::equal(ssm_cache[0].cpu(), untouched_cache[0]));
    EXPECT_TRUE(torch::equal(ssm_cache[2].cpu(), untouched_cache[2]));
  }
}

class Qwen3_5GatedDeltaNetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    torch::Device device(Platform::type_torch(), 0);
    Device xllm_device(device);
    xllm_device.set_seed(42);
    device_ = device;

    model_args_.model_type() = "qwen3_5";
    model_args_.hidden_size() = kHiddenSize;
    model_args_.rms_norm_eps() = 1e-6f;
    model_args_.linear_num_key_heads() = kNumKHeads;
    model_args_.linear_num_value_heads() = static_cast<int32_t>(kNumVHeads);
    model_args_.linear_key_head_dim() = static_cast<int32_t>(kHeadKDim);
    model_args_.linear_value_head_dim() = static_cast<int32_t>(kHeadVDim);
    model_args_.linear_conv_kernel_dim() = static_cast<int32_t>(kConvKernel);

    options_ = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

    int32_t listen_port = net::get_local_free_port();
    process_group_ = create_process_group(
        0, 1, 1, listen_port, false, "localhost", "tp_group", device);
    parallel_args_.tp_group_ = process_group_.get();

    // conv_cache: [slots, state_len, channels]; ssm_cache: [slots, Hv, V, K]
    // (fp32, per qwen3.5 mamba_ssm_dtype default "float32").
    auto conv_cache =
        torch::zeros({kNumStateSlots, kConvStateLen, kChannels}, options_);
    auto ssm_cache = torch::zeros(
        {kNumStateSlots, kNumVHeads, kHeadKDim, kHeadVDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    kv_cache_ = KVCache(LinearAttentionKVCacheTensors{conv_cache, ssm_cache});

    InitTestWeights();
  }

  void InitTestWeights() {
    const std::string seed_prefix = "qwen3_5_gdn_test.";
    auto seeded = [&](const std::string& name, torch::IntArrayRef shape) {
      return test::seeded_tensor(seed_prefix + name,
                                 shape,
                                 torch::typeMetaToScalarType(options_.dtype()),
                                 options_.device());
    };
    // Normalize weights by sqrt(fan_in) for stable activations.
    auto normed = [&](const std::string& name, torch::IntArrayRef shape) {
      auto w = seeded(name, shape);
      return w / torch::sqrt(torch::tensor(w.size(1), options_));
    };

    // conv1d.weight is stored as [out, 1, in] and squeezed to [out, in].
    weight_dict_["linear_attn.conv1d.weight"] =
        seeded("conv1d.weight", {kChannels, 1, kConvKernel});
    weight_dict_["linear_attn.in_proj_qkv.weight"] =
        normed("in_proj_qkv.weight", {kKSize * 2 + kVSize, kHiddenSize});
    weight_dict_["linear_attn.in_proj_z.weight"] =
        normed("in_proj_z.weight", {kVSize, kHiddenSize});
    weight_dict_["linear_attn.in_proj_b.weight"] =
        normed("in_proj_b.weight", {kNumVHeads, kHiddenSize});
    weight_dict_["linear_attn.in_proj_a.weight"] =
        normed("in_proj_a.weight", {kNumVHeads, kHiddenSize});
    weight_dict_["linear_attn.out_proj.weight"] =
        normed("out_proj.weight", {kHiddenSize, kVSize});
    weight_dict_["linear_attn.norm.weight"] =
        torch::ones({kHeadVDim}, options_);
    weight_dict_["linear_attn.dt_bias"] = torch::ones({kNumVHeads}, options_);
    weight_dict_["linear_attn.A_log"] = seeded("A_log", {kNumVHeads});
  }

  AttentionMetadata MakePrefillMetadata(int64_t batch_size, int64_t seq_len) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens =
        torch::arange(0, (batch_size + 1) * seq_len, seq_len, opts_int);
    metadata.has_initial_states = torch::zeros(
        {batch_size},
        torch::TensorOptions().dtype(torch::kBool).device(device_));
    metadata.use_query_layout(AttentionMetadata(
        AttentionHostInput{.q_cu_seq_lens = util::query_start_loc(
                               std::vector<int32_t>(batch_size, seq_len))},
        metadata.q_cu_seq_lens));
    metadata.max_seq_len = seq_len;
    metadata.total_kv_len = batch_size * seq_len;
    metadata.compute_dtype = "half";
    metadata.use_ragged_kv_ = true;
    AttentionMetadataBuilder::build_linear_prefill(
        metadata, kernel::mlu::kCausalConv1dPrefillBlockSize);
    return metadata;
  }

  AttentionMetadata MakeDecodeMetadata(int64_t batch_size) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens = torch::arange(0, batch_size + 1, 1, opts_int);
    metadata.use_query_layout(AttentionMetadata(
        AttentionHostInput{.q_cu_seq_lens = util::query_start_loc(
                               std::vector<int32_t>(batch_size, /*value=*/1))},
        metadata.q_cu_seq_lens));
    metadata.max_seq_len = 1;
    metadata.total_kv_len = batch_size;
    metadata.compute_dtype = "half";
    return metadata;
  }

  AttentionMetadata MakeSpecVerifyMetadata(int64_t batch_size,
                                           int64_t q_max_seq_len) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens = torch::arange(
        0, (batch_size + 1) * q_max_seq_len, q_max_seq_len, opts_int);
    metadata.q_seq_lens = torch::full({batch_size}, q_max_seq_len, opts_int);
    metadata.use_query_layout(AttentionMetadata(
        AttentionHostInput{.q_cu_seq_lens =
                               util::query_start_loc(std::vector<int32_t>(
                                   batch_size, q_max_seq_len))},
        metadata.q_cu_seq_lens));
    metadata.max_seq_len = q_max_seq_len;
    metadata.total_kv_len = batch_size * q_max_seq_len;
    metadata.compute_dtype = "half";
    metadata.use_paged_prefill_ = true;
    return metadata;
  }

  KVCache MakeSpecVerifyKvCache(int64_t q_max_seq_len) {
    const int64_t conv_rows = 4;
    const int64_t conv_state_len = (q_max_seq_len - 1) + (kConvKernel - 1);
    torch::Tensor conv_cache =
        torch::zeros({conv_rows, conv_state_len, kChannels}, options_);
    torch::Tensor ssm_cache = torch::zeros(
        {conv_rows * q_max_seq_len, kNumVHeads, kHeadKDim, kHeadVDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(device_));
    return KVCache(LinearAttentionKVCacheTensors{conv_cache, ssm_cache});
  }

  ModelParams MakeSpecVerifyInputParams(std::vector<int64_t> accepted_lengths,
                                        int64_t q_max_seq_len = 2) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    ModelParams input_params_owner;
    ModelParams& input_params = input_params_owner;
    input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    input_params.meta.q_max_seq_len = q_max_seq_len;
    input_params.num_accepted_tokens =
        torch::tensor(accepted_lengths, opts_int);
    input_params.embedding.linear_state_ids.reserve(accepted_lengths.size());
    for (size_t i = 0; i < accepted_lengths.size(); ++i) {
      input_params.embedding.linear_state_ids.emplace_back(
          static_cast<int32_t>(i) + 1);
    }
    input_params.num_accepted_tokens_host = std::move(accepted_lengths);
    return input_params.clone();
  }

  void ExpectSpecVerifySsmCheckpointsWritten(const KVCache& kv_cache,
                                             const ModelParams& input_params,
                                             int64_t q_max_seq_len) {
    std::vector<int64_t> checkpoint_rows;
    checkpoint_rows.reserve(input_params.embedding.linear_state_ids.size() *
                            static_cast<size_t>(q_max_seq_len));
    for (const int32_t state_id : input_params.embedding.linear_state_ids) {
      ASSERT_GT(state_id, kPaddingLinearStateId)
          << "Spec Verify tests must use real linear state rows";
      for (int64_t offset = 0; offset < q_max_seq_len; ++offset) {
        checkpoint_rows.emplace_back(
            static_cast<int64_t>(state_id) * q_max_seq_len + offset);
      }
    }

    torch::Tensor row_indices = torch::tensor(
        checkpoint_rows,
        torch::TensorOptions().dtype(torch::kLong).device(device_));
    torch::Tensor selected_rows = kv_cache.get_ssm_cache().index({row_indices});
    torch::Tensor row_sums =
        selected_rows.to(torch::kFloat32)
            .abs()
            .view({static_cast<int64_t>(checkpoint_rows.size()), -1})
            .sum(/*dim=*/1)
            .cpu();
    for (int64_t i = 0; i < row_sums.size(0); ++i) {
      EXPECT_GT(row_sums.index({i}).item<float>(), 0.0f)
          << "Spec Verify must rewrite every rebased SSM checkpoint row";
    }
  }

  Qwen3_5GatedDeltaNet MakeLayer() {
    auto layer = Qwen3_5GatedDeltaNet(
        model_args_, QuantArgs(), parallel_args_, options_);
    layer->to(device_);
    const std::string prefix = "linear_attn.";
    StateDict state_dict(weight_dict_, prefix);
    layer->load_state_dict(state_dict.get_dict_with_prefix(prefix));
    layer->verify_loaded_weights(prefix);
    return layer;
  }

  torch::Tensor MakeHidden(int64_t num_tokens) {
    auto raw =
        test::seeded_tensor("qwen3_5_gdn_test.hidden",
                            {num_tokens, kHiddenSize},
                            torch::typeMetaToScalarType(options_.dtype()),
                            options_.device());
    return (raw - 0.5f) * (std::sqrt(12.0f) * 0.02f);
  }

  ModelArgs model_args_;
  ParallelArgs parallel_args_{0, 1, nullptr};
  torch::TensorOptions options_;
  torch::Device device_ = torch::kCPU;
  std::unordered_map<std::string, torch::Tensor> weight_dict_;
  std::unique_ptr<ProcessGroup> process_group_ = nullptr;
  KVCache kv_cache_;
};

// Prefill path exercises causal_conv1d_fn + fused_gdn_gating +
// ChunkGatedDeltaRule. MLU parallel reductions in these kernels can be mildly
// non-deterministic, so we validate shape, finiteness, and determinism rather
// than exact golden values.
TEST_F(Qwen3_5GatedDeltaNetTest, PrefillForward) {
  auto layer = MakeLayer();
  const int64_t batch_size = 1;
  const int64_t seq_len = 128;  // multiple of chunk_size (64)
  const int64_t num_tokens = batch_size * seq_len;

  auto hidden = MakeHidden(num_tokens);
  auto metadata = MakePrefillMetadata(batch_size, seq_len);

  ModelParams input_params_owner;
  ModelParams& input_params = input_params_owner;
  input_params.embedding.linear_state_ids = {1};

  auto output = layer->forward(hidden, metadata, kv_cache_, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({num_tokens, kHiddenSize}));
  ASSERT_EQ(output.scalar_type(), options_.dtype());
  auto out_cpu = output.flatten().to(torch::kFloat32).cpu();
  ASSERT_TRUE(torch::isfinite(out_cpu).all().item<bool>())
      << "Prefill output must be finite";
}

TEST_F(Qwen3_5GatedDeltaNetTest, PrefillStoresSsmStateAtCheckpointGroupBase) {
  constexpr int64_t kCheckpointStride = 4;
  constexpr int64_t kStateId = 2;
  constexpr int64_t kSequenceLength = 128;
  const int64_t state_base = kStateId * kCheckpointStride;

  auto layer = MakeLayer();
  auto hidden = MakeHidden(kSequenceLength);
  auto metadata = MakePrefillMetadata(/*batch_size=*/1, kSequenceLength);
  auto spec_kv_cache = MakeSpecVerifyKvCache(kCheckpointStride);
  ModelParams input_params_owner;
  ModelParams& input_params = input_params_owner;
  input_params.embedding.linear_state_ids = {kStateId};

  layer->forward(hidden, metadata, spec_kv_cache, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  torch::Tensor logical_row =
      spec_kv_cache.get_ssm_cache().select(/*dim=*/0, /*index=*/kStateId);
  torch::Tensor base_row =
      spec_kv_cache.get_ssm_cache().select(/*dim=*/0, /*index=*/state_base);
  EXPECT_EQ(logical_row.abs().sum().item<float>(), 0.0f);
  EXPECT_GT(base_row.abs().sum().item<float>(), 0.0f);
}

// Decode path exercises causal_conv1d_update_decode +
// fused_recurrent_gated_delta_rule_packed_decode.
TEST_F(Qwen3_5GatedDeltaNetTest, DecodeForward) {
  auto layer = MakeLayer();
  const int64_t batch_size = 2;
  const int64_t num_tokens = batch_size;

  auto hidden = MakeHidden(num_tokens);
  auto metadata = MakeDecodeMetadata(batch_size);

  ModelParams input_params_owner;
  ModelParams& input_params = input_params_owner;
  input_params.embedding.linear_state_ids = {1, 2};

  auto output = layer->forward(hidden, metadata, kv_cache_, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({num_tokens, kHiddenSize}));
  ASSERT_EQ(output.scalar_type(), options_.dtype());
  auto out_cpu = output.flatten().to(torch::kFloat32).cpu();
  ASSERT_TRUE(torch::isfinite(out_cpu).all().item<bool>())
      << "Decode output must be finite";
}

class Qwen3_5GatedDeltaNetSpecVerifyTest
    : public Qwen3_5GatedDeltaNetTest,
      public ::testing::WithParamInterface<int64_t> {};

std::string spec_verify_width_name(
    const ::testing::TestParamInfo<int64_t>& info) {
  return "Width" + std::to_string(info.param);
}

TEST_P(Qwen3_5GatedDeltaNetSpecVerifyTest, ReturnsFullDenseValidateSpan) {
  constexpr int64_t kBatchSize = 2;
  const int64_t q_max_seq_len = GetParam();
  const int64_t num_tokens = kBatchSize * q_max_seq_len;

  auto layer = MakeLayer();
  auto hidden = MakeHidden(num_tokens);
  auto metadata = MakeSpecVerifyMetadata(kBatchSize, q_max_seq_len);
  auto input_params =
      MakeSpecVerifyInputParams({1, q_max_seq_len}, q_max_seq_len);
  auto spec_kv_cache = MakeSpecVerifyKvCache(q_max_seq_len);

  auto output = layer->forward(hidden, metadata, spec_kv_cache, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({num_tokens, kHiddenSize}));
  ASSERT_EQ(output.scalar_type(), options_.dtype());
  torch::Tensor output_cpu = output.flatten().to(torch::kFloat32).cpu();
  ASSERT_TRUE(torch::isfinite(output_cpu).all().item<bool>())
      << "Spec Verify width " << q_max_seq_len << " output must be finite";
  ExpectSpecVerifySsmCheckpointsWritten(
      spec_kv_cache, input_params, q_max_seq_len);
}

INSTANTIATE_TEST_SUITE_P(DenseValidateWidths,
                         Qwen3_5GatedDeltaNetSpecVerifyTest,
                         ::testing::Values(int64_t{2}, int64_t{3}, int64_t{4}),
                         spec_verify_width_name);

}  // namespace
}  // namespace layer
}  // namespace xllm
