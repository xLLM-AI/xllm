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

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/forward_input_factory.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/sequence.h"
#include "core/framework/request/stopping_checker.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "worker.pb.h"

namespace xllm {
namespace {

class MultimodalForwardInputFactoryTest : public ::testing::Test {
 protected:
  MultimodalForwardInputFactoryTest() {
    stopping_checker_.set_max_generated_tokens(/*max_generated_tokens=*/8);
  }

  Sequence make_sequence(const std::vector<int32_t>& tokens,
                         const std::string& request_id,
                         bool is_graph_warmup = false) {
    SequenceParams params;
    params.seq_capacity = tokens.size() + 8;
    params.sampling_param = &sampling_params_;
    params.stopping_checker = &stopping_checker_;
    params.request_id = request_id;
    params.is_graph_warmup = is_graph_warmup;
    params.echo = false;
    params.skip_special_tokens = true;
    params.logprobs = false;
    IncrementalDecoder decoder(/*prompt=*/"",
                               /*num_prompt_tokens=*/tokens.size(),
                               /*echo=*/false,
                               /*skip_special_tokens=*/true);
    return Sequence(/*index=*/0,
                    tokens,
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    params);
  }

  void expect_packed_metadata(const ForwardInput& input) {
    proto::PackedForwardInput packed;
    ASSERT_TRUE(input.to_packed_proto(&packed));
    ForwardInput lazy(/*is_multimodal=*/true);
    ASSERT_TRUE(lazy.from_packed_proto(packed));
    const ForwardInput decoded =
        lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
    EXPECT_EQ(decoded.input_params.meta.is_graph_warmup,
              input.input_params.meta.is_graph_warmup);
  }

  RequestSamplingParam sampling_params_;
  StoppingChecker stopping_checker_;
};

class ScopedGraphMode final {
 public:
  explicit ScopedGraphMode(bool enabled)
      : config_(ExecutionConfig::get_instance()),
        previous_value_(config_.enable_graph()) {
    config_.enable_graph(enabled);
  }

  ~ScopedGraphMode() { config_.enable_graph(previous_value_); }

 private:
  ExecutionConfig& config_;
  bool previous_value_;
};

TEST_F(MultimodalForwardInputFactoryTest,
       PreservesMixedRankTypesAndDpMetadata) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(manager_options);
  Sequence prefill = make_sequence({1, 2, 3}, "prefill");
  prefill.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
  Sequence decode = make_sequence({4, 5}, "decode");
  decode.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
  decode.kv_state().set_kv_cache_tokens_num(2);
  decode.append_token(Token(6));

  BatchGroup batches(2);
  batches[0].add(&prefill);
  batches[1].add(&decode);
  ForwardInputFactoryOptions options;
  options.input_options.use_vlm_transport = true;
  options.dp_size = 2;
  options.input_options.build_eplb_decode_token_mask = true;
  ModelArgs model_args;
  model_args.n_layers(1).n_routed_experts(4);
  auto controller =
      EplbController::create(model_args,
                             /*worker_num=*/2,
                             /*ep_size=*/2,
                             EplbControllerConfig{.enabled = true});
  ForwardInputFactory factory(options);
  factory.set_eplb_controller(controller.get());
  std::vector<ForwardInput> inputs;
  factory.create_inputs(batches, ModelArgs(), inputs);

  ASSERT_EQ(inputs.size(), 2u);
  EXPECT_TRUE(inputs[0].input_params.meta.batch_forward_type.is_prefill());
  EXPECT_TRUE(inputs[1].input_params.meta.batch_forward_type.is_decode());
  EXPECT_TRUE(torch::equal(inputs[0].host_token_ids(),
                           torch::tensor({1, 2, 3}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(inputs[1].host_token_ids(),
                           torch::tensor({6}, torch::kInt32)));
  for (const auto& input : inputs) {
    EXPECT_TRUE(
        torch::equal(input.input_params.expert.eplb_decode_token_mask,
                     torch::tensor({false, false, false, true}, torch::kBool)));
    EXPECT_EQ(input.input_params.expert.eplb_info.prepare_token, -1);
    EXPECT_EQ(input.input_params.expert.eplb_info.activation_token, -1);
    const auto& parallel = input.input_params.parallel;
    EXPECT_EQ(parallel.dp_global_token_nums, (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(parallel.raw_dp_global_token_nums, (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(parallel.dp_global_sequence_nums, (std::vector<int32_t>{1, 1}));
    EXPECT_EQ(parallel.dp_global_kv_max_seq_lens, (std::vector<int32_t>{3, 3}));
    EXPECT_EQ(parallel.dp_is_decode, (std::vector<int32_t>{0, 1}));
  }
}

TEST_F(MultimodalForwardInputFactoryTest,
       EmptyRankUsesInstanceGraphDecodeOption) {
  for (const bool enable_graph : {false, true}) {
    SCOPED_TRACE(enable_graph);
    for (const bool is_decode : {false, true}) {
      SCOPED_TRACE(is_decode);
      ScopedGraphMode graph_mode(/*enabled=*/!enable_graph);
      BlockManager::Options manager_options;
      manager_options.num_blocks(4).block_size(4);
      BlockManagerImpl manager(manager_options);
      Sequence sequence = make_sequence({1, 2}, "request");
      sequence.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
      if (is_decode) {
        sequence.kv_state().set_kv_cache_tokens_num(2);
        sequence.append_token(Token(3));
      }
      BatchGroup batches(2);
      batches[1].add(&sequence);
      ForwardInputFactoryOptions options;
      options.input_options.use_vlm_transport = true;
      options.dp_size = 2;
      options.enable_graph = enable_graph;
      ForwardInputFactory factory(options);
      options.enable_graph = !enable_graph;
      std::vector<ForwardInput> inputs;
      factory.create_inputs(batches, ModelArgs(), inputs);

      ASSERT_EQ(inputs.size(), 2u);
      EXPECT_FALSE(inputs[0].token_ids.defined());
      EXPECT_EQ(inputs[0].input_params.meta.batch_forward_type.is_decode(),
                is_decode);
      EXPECT_EQ(inputs[0].input_params.meta.num_sequences, 0);
      for (const auto& input : inputs) {
        EXPECT_EQ(input.input_params.parallel.dp_global_token_nums,
                  (std::vector<int32_t>{0, is_decode ? 1 : 2}));
        EXPECT_EQ(input.input_params.parallel.dp_global_sequence_nums,
                  (std::vector<int32_t>{0, 1}));
        EXPECT_EQ(input.input_params.parallel.dp_is_decode,
                  (std::vector<int32_t>{enable_graph && is_decode ? 1 : 0,
                                        is_decode ? 1 : 0}));
      }
    }
  }
}

TEST_F(MultimodalForwardInputFactoryTest, AllEmptyGroupClearsPreviousInputs) {
  ScopedGraphMode graph_mode(/*enabled=*/false);
  ForwardInputFactoryOptions options;
  options.input_options.use_vlm_transport = true;
  options.dp_size = 2;
  options.enable_graph = true;
  ForwardInputFactory factory(options);
  std::vector<ForwardInput> inputs(1);
  inputs[0].token_ids = torch::tensor({42}, torch::kInt32);
  BatchGroup batches(2);
  factory.create_inputs(batches, ModelArgs(), inputs);

  ASSERT_EQ(inputs.size(), 2u);
  for (const auto& input : inputs) {
    EXPECT_FALSE(input.token_ids.defined());
    EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_empty());
    EXPECT_EQ(input.input_params.parallel.dp_global_token_nums,
              (std::vector<int32_t>{0, 0}));
    EXPECT_EQ(input.input_params.parallel.dp_is_decode,
              (std::vector<int32_t>{0, 0}));
  }
}

TEST_F(MultimodalForwardInputFactoryTest,
       PropagatesWarmupToEmptyRanksAndClearsIt) {
  for (const uint32_t active_rank : {0u, 1u}) {
    SCOPED_TRACE(active_rank);
    BlockManager::Options manager_options;
    manager_options.num_blocks(4).block_size(4);
    BlockManagerImpl manager(manager_options);
    Sequence warmup = make_sequence({1, 2}, "warmup", /*is_graph_warmup=*/true);
    warmup.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
    warmup.kv_state().set_kv_cache_tokens_num(2);
    warmup.append_token(Token(3));
    ForwardInputFactoryOptions options;
    options.input_options.use_vlm_transport = true;
    options.dp_size = 2;
    options.enable_graph = true;
    ForwardInputFactory factory(options);
    BatchGroup batches(2);
    batches[active_rank].add(&warmup);
    std::vector<ForwardInput> inputs;
    EXPECT_TRUE(factory.create_inputs(batches, ModelArgs{}, inputs));
    ASSERT_EQ(inputs.size(), 2u);
    for (const auto& input : inputs) {
      EXPECT_TRUE(input.input_params.meta.is_graph_warmup);
      EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_decode());
      expect_packed_metadata(input);
    }

    Sequence request = make_sequence({4, 5}, "request");
    request.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
    BatchGroup serving_batches(2);
    serving_batches[1 - active_rank].add(&request);
    std::vector<ForwardInput> serving_inputs;
    EXPECT_FALSE(
        factory.create_inputs(serving_batches, ModelArgs{}, serving_inputs));
    for (const auto& input : serving_inputs) {
      EXPECT_FALSE(input.input_params.meta.is_graph_warmup);
      expect_packed_metadata(input);
    }

    BatchGroup empty_batches(2);
    EXPECT_FALSE(factory.create_inputs(empty_batches, ModelArgs{}, inputs));
    for (const auto& input : inputs) {
      EXPECT_FALSE(input.input_params.meta.is_graph_warmup);
    }
  }
}

}  // namespace
}  // namespace xllm
