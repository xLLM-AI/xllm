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

#include "core/runtime/executor.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_type.h"
#include "core/platform/platform.h"
#include "core/runtime/base_executor_impl.h"
#include "core/runtime/executor_impl_factory.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

class RoutingTestModel final : public CausalLM {
 public:
  std::string executor_type() const override { return executor_hint; }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelParams& params) override {
    const auto& embedding = params.embedding.input_embedding;
    const auto input =
        embedding.defined() ? embedding.squeeze(/*dim=*/1) : tokens;
    return ModelOutput((input + positions).unsqueeze(/*dim=*/1));
  }

  MMDict encode(const MMBatchData& inputs) override {
    ++encoder_calls;
    return {{"image|embedding", inputs.get(/*key=*/"pixel_values").value()}};
  }

  MultimodalEmbeddings get_input_embeddings(const torch::Tensor& tokens,
                                            const MMBatchData& media) override {
    ++embedding_calls;
    return media.merge_visual_embeddings(tokens.unsqueeze(/*dim=*/1).clone());
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& /*selected_indices*/) override {
    return hidden_states;
  }

  void load_model(std::unique_ptr<ModelLoader> /*loader*/) override {}
  void prepare_expert_weight(
      int32_t /*layer_id*/,
      const std::vector<int32_t>& /*expert_ids*/) override {}
  void update_expert_weight(int32_t /*layer_id*/) override {}
  torch::Device device() const override { return torch::Device(torch::kCPU); }
  const torch::TensorOptions& options() const override { return options_; }

  std::string executor_hint;
  std::string selected_executor_type;
  int32_t encoder_calls = 0;
  int32_t embedding_calls = 0;
  int32_t executor_runs = 0;
  int32_t graph_prepares = 0;
  torch::Tensor prepared_positions;

 private:
  torch::TensorOptions options_ = torch::TensorOptions().device(torch::kCPU);
};

// Observe graph delegation without requiring a device graph runtime.
class RoutingTestExecutor final : public ExecutorImpl {
 public:
  explicit RoutingTestExecutor(RoutingTestModel* model) : model_(model) {}

  ModelOutput run(const torch::Tensor& tokens,
                  const torch::Tensor& positions,
                  std::vector<KVCache>& kv_caches,
                  ModelParams& params) override {
    ++model_->executor_runs;
    return model_->forward(tokens, positions, kv_caches, params);
  }

  void prepare_graph_input(const torch::Tensor& /*tokens*/,
                           const torch::Tensor& positions,
                           std::vector<KVCache>& /*kv_caches*/,
                           ModelParams& /*params*/) override {
    ++model_->graph_prepares;
    model_->prepared_positions = positions;
  }

 private:
  RoutingTestModel* model_;
};

TEST(ExecutorTest, ExecutorSelectionFollowsModelContext) {
  for (const std::string executor_type : {"python", "llm", "vlm", "explicit"}) {
    ASSERT_TRUE(ExecutorImplFactory::get_instance().register_creator(
        executor_type,
        "model_impl_routing_test",
        [executor_type](CausalLM* model,
                        const ModelArgs& /*args*/,
                        const torch::Device& /*device*/,
                        const runtime::Options& /*options*/) {
          auto* routing_model = dynamic_cast<RoutingTestModel*>(model);
          EXPECT_NE(routing_model, nullptr);
          routing_model->selected_executor_type = executor_type;
          return std::make_unique<RoutingTestExecutor>(routing_model);
        }));
  }
  ModelConfig& config = ModelConfig::get_instance();
  const std::string previous_impl = config.model_impl();
  ScopeGuard restore_config([&] { config.model_impl(previous_impl); });
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  const torch::Tensor tokens = torch::tensor({1, 2}, torch::kInt32);
  const torch::Tensor positions = torch::tensor({3, 4}, torch::kInt32);
  std::vector<KVCache> caches;
  for (const bool multimodal : {false, true}) {
    SCOPED_TRACE(multimodal);
    ModelArgs args;
    args.supports_multimodal(multimodal);
    ModelParams params;
    for (const std::string implementation : {"native", "python", "py", ""}) {
      const bool is_python = ModelConfig::is_python_model_impl(implementation);
      config.model_impl(is_python ? "native" : "python");
      ModelContext context(parallel_args,
                           args,
                           QuantArgs{},
                           torch::TensorOptions().device(torch::kCPU));
      context.set_model_impl(implementation);
      runtime::Options options;
      options.multimodal(multimodal)
          .enable_graph(/*value=*/false)
          .model_impl(implementation)
          .extension_impl("model_impl_routing_test");
      const std::string default_executor =
          is_python ? "python" : (multimodal ? "vlm" : "llm");
      for (const bool explicit_executor : {false, true}) {
        SCOPED_TRACE(implementation);
        SCOPED_TRACE(explicit_executor);
        RoutingTestModel model;
        if (explicit_executor) {
          model.executor_hint = "explicit";
        }
        Executor executor(&model, context, options);
        const std::string expected_executor =
            explicit_executor ? model.executor_hint : default_executor;
        EXPECT_EQ(model.selected_executor_type, expected_executor);
        const ModelOutput output =
            executor.forward(tokens, positions, caches, params);
        EXPECT_TRUE(torch::equal(output.hidden_states,
                                 (tokens + positions).unsqueeze(/*dim=*/1)));
        EXPECT_EQ(model.executor_runs, 1);
      }
    }
  }
}

TEST(ExecutorTest, NativeImagePrefillReusesAndClearsCachedEmbeddings) {
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  ModelArgs args;
  args.supports_multimodal(/*value=*/true);
  ModelContext context(parallel_args,
                       args,
                       QuantArgs{},
                       torch::TensorOptions().device(torch::kCPU));
  context.set_model_impl("native");
  runtime::Options options;
  options.multimodal(/*value=*/true)
      .max_encoder_cache_size(/*value=*/1)
      .enable_graph(/*value=*/false)
      .enable_prefill_piecewise_graph(/*value=*/false);
  RoutingTestModel model;
  Executor executor(&model, context, options);
  std::vector<KVCache> caches;
  const auto tokens = torch::tensor({1, 2}, torch::kInt32);
  const auto positions = torch::tensor({0, 1}, torch::kInt32);
  const auto pixels =
      torch::tensor(/*values=*/{{3}, {8}}, /*options=*/torch::kInt32);
  auto prefill = [&] {
    MMData data;
    MMDataItem& item = data.add(MMType::IMAGE);
    item.add("pixel_values", pixels);
    auto& state = item.mutable_state();
    state.mutable_seq_index() = 0;
    state.mutable_mm_token_mask() = torch::ones({2}, torch::kBool);
    state.mutable_mm_token_num() = 2;
    state.mutable_token_pos().length = 2;
    state.mutable_schedule_data().end_pos = 2;
    state.mutable_schedule_data().key.data[0] = 1;
    ModelParams params;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.attention.host.q_cu_seq_lens = {0, 2};
    params.attention.host.kv_seq_lens = {2};
    MMBatchData media;
    media.batch({std::move(data)});
    return executor.forward(tokens, positions, caches, params, &media)
        .hidden_states;
  };

  EXPECT_TRUE(torch::equal(prefill(), pixels + positions.unsqueeze(/*dim=*/1)));
  EXPECT_TRUE(torch::equal(prefill(), pixels + positions.unsqueeze(/*dim=*/1)));
  EXPECT_EQ(model.encoder_calls, 1);
  executor.clear_multimodal_cache();
  EXPECT_TRUE(torch::equal(prefill(), pixels + positions.unsqueeze(/*dim=*/1)));
  EXPECT_EQ(model.encoder_calls, 2);
  EXPECT_EQ(model.embedding_calls, 3);
}

TEST(ExecutorTest, RoutingUsesIndependentInstanceGraphModes) {
  static const bool registered =
      ExecutorImplFactory::get_instance().register_creator(
          Platform::type_str(),
          "executor_graph_options_test",
          [](CausalLM* model,
             const ModelArgs& /*args*/,
             const torch::Device& /*device*/,
             const runtime::Options& options) {
            EXPECT_TRUE(options.enable_graph() ||
                        options.enable_prefill_piecewise_graph());
            return std::make_unique<RoutingTestExecutor>(
                dynamic_cast<RoutingTestModel*>(model));
          });
  ASSERT_TRUE(registered);
  ExecutionConfig& config = ExecutionConfig::get_instance();
  const ExecutionConfig previous_config = config;
  ScopeGuard restore_config([&] { config = previous_config; });
  const torch::Tensor tokens = torch::tensor({1, 2, 3}, torch::kInt32);
  const torch::Tensor positions =
      torch::tensor({{10, 20, 30}, {40, 50, 60}, {70, 80, 90}}, torch::kInt32);
  const torch::Tensor expected =
      torch::tensor({11, 22, 33}, torch::kInt32).unsqueeze(/*dim=*/1);
  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.q_max_seq_len = 1;
  params.attention.host.q_cu_seq_lens = {0, 1, 2, 3};
  params.meta.num_sequences = 3;
  ModelArgs args;
  args.supports_multimodal(/*value=*/true).rope_scaling_rope_type("mrope");

  struct GraphModeCase {
    bool decode;
    bool prefill;
  };
  const std::vector<GraphModeCase> cases{
      {false, false}, {true, false}, {false, true}, {true, true}};
  for (const auto& test_case : cases) {
    const bool enable_graph = test_case.decode;
    SCOPED_TRACE(enable_graph);
    SCOPED_TRACE(test_case.prefill);
    config.enable_graph(!enable_graph);
    runtime::Options options;
    options.multimodal(/*value=*/true)
        .max_encoder_cache_size(0)
        .extension_impl("executor_graph_options_test")
        .enable_graph(enable_graph)
        .enable_prefill_piecewise_graph(test_case.prefill);
    RoutingTestModel model;
    BaseExecutorImpl executor(&model, args, model.device(), options);
    options.enable_graph(!enable_graph)
        .enable_prefill_piecewise_graph(!test_case.prefill);
    std::vector<KVCache> caches;

    executor.prepare_graph_input(tokens, positions, caches, params);
    EXPECT_EQ(model.graph_prepares, enable_graph ? 1 : 0);
    if (enable_graph) {
      EXPECT_TRUE(torch::equal(model.prepared_positions, positions[0]));
    }
    for (int32_t step = 0; step < 2; ++step) {
      config.enable_graph(step == 0 ? !enable_graph : enable_graph);
      const ModelOutput output =
          executor.run(tokens, positions, caches, params);
      EXPECT_TRUE(torch::equal(output.hidden_states, expected));
      EXPECT_EQ(model.executor_runs, enable_graph ? step + 1 : 0);
    }
    EXPECT_EQ(model.encoder_calls, 0);
    EXPECT_EQ(model.embedding_calls, 0);

    ModelParams prefill_params;
    prefill_params.meta.batch_forward_type = BatchForwardType::PREFILL;
    prefill_params.meta.num_sequences = 1;
    prefill_params.meta.q_max_seq_len = 3;
    prefill_params.attention.host.q_cu_seq_lens = {0, 3};
    prefill_params.attention.host.kv_seq_lens = {3};
    MMItemVec images;
    for (const int32_t offset : {0, 2}) {
      const auto pixel = torch::full(/*size=*/{1, 1},
                                     /*fill_value=*/7 + offset,
                                     /*options=*/torch::kInt32);
      auto& state =
          images
              .emplace_back(
                  /*type=*/MMType::IMAGE, MMDict{{"pixel_values", pixel}})
              .mutable_state();
      state.mutable_token_pos() = {offset, 1};
      state.mutable_mm_token_num() = 1;
      state.mutable_seq_index() = 0;
      state.mutable_schedule_data().end_pos = 1;
      state.mutable_mm_token_mask() =
          torch::ones(/*size=*/{1}, /*options=*/torch::kBool);
    }
    MMBatchData media(
        std::vector<MMData>{MMData(/*type=*/MMType::IMAGE, std::move(images))});
    const ModelOutput output = executor.run_multimodal(
        tokens, positions, caches, prefill_params, media);
    EXPECT_FALSE(prefill_params.embedding.input_embedding.defined());
    EXPECT_TRUE(prefill_params.embedding.deep_stacks_.empty());
    const auto encoded_tokens =
        torch::tensor(/*values=*/{7, 2, 9}, /*options=*/torch::kInt32);
    EXPECT_TRUE(
        torch::equal(output.hidden_states,
                     (encoded_tokens + positions).unsqueeze(/*dim=*/1)));
    const bool uses_prefill_executor = enable_graph || test_case.prefill;
    EXPECT_EQ(model.encoder_calls, 1);
    EXPECT_EQ(model.embedding_calls, 1);
    EXPECT_EQ(model.executor_runs,
              (enable_graph ? 2 : 0) + (uses_prefill_executor ? 1 : 0));
  }
}

}  // namespace
}  // namespace xllm
