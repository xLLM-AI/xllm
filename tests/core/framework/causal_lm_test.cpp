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

#include "core/framework/model/causal_lm.h"

#include <gtest/gtest.h>

#include <memory>
#include <variant>
#include <vector>

#include "models/model_registry.h"

namespace xllm {
namespace {

class TestDecoder {
 public:
  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& parameters) {
    (void)tokens;
    (void)positions;
    (void)kv_caches;
    (void)parameters;
    return ModelOutput();
  }

  // Stand-in projection with vocab_size == hidden_size.
  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) {
    if (seleted_idxes.defined()) {
      return hidden_states.index_select(/*dim=*/0, seleted_idxes);
    }
    return hidden_states;
  }

  void load_model(std::unique_ptr<ModelLoader> loader) { (void)loader; }
};

class TwoArgLogitsModel : public TestDecoder {
 public:
  TwoArgLogitsModel*& model() { return decoder_; }

  void prepare_expert_weight(int32_t, const std::vector<int32_t>&) {}
  void update_expert_weight(int32_t) {}

 private:
  TwoArgLogitsModel* decoder_ = this;
};

class TextDecoderImpl final : public TwoArgLogitsModel,
                              public torch::nn::Module {
 public:
  explicit TextDecoderImpl(const ModelContext& /*context*/) {}
};
TORCH_MODULE(TextDecoder);

class VisionDecoderImpl final : public TestDecoder, public torch::nn::Module {
 public:
  explicit VisionDecoderImpl(const ModelContext& /*context*/) {
    register_parameter("vision_weight", torch::ones({1}));
  }

  TextDecoder& language_model() { return language_; }
  MMDict get_multimodal_embeddings(const ModelParams& params) {
    return {{"image|embedding", params.embedding.input_embedding}};
  }

  torch::Tensor get_input_embeddings(const torch::Tensor& input_ids,
                                     ModelParams& params) {
    return params.embedding.input_embedding.index_select(/*dim=*/0, input_ids);
  }

  bool supports_eplb() const { return true; }

  void start_expert_weight_transfer(int32_t /*layer_id*/) {
    ADD_FAILURE() << "Multimodal models must not start expert transfers";
  }

  bool last_prepare_expert_weight_ok(int32_t /*layer_id*/) const {
    return false;
  }

 private:
  TextDecoder language_{ModelContext{}};
};
TORCH_MODULE(VisionDecoder);

REGISTER_CAUSAL_MODEL(test_dual_mode_decoder, TextDecoder);
REGISTER_CAUSAL_MODEL(test_dual_mode_decoder, VisionDecoder);

TEST(CausalLMImplTest, SameNameNativeModulesSelectTextAndVisionFactories) {
  const auto text_factory = ModelRegistry::get_causal_factory(
      "test_dual_mode_decoder", "native", /*multimodal=*/false);
  const auto vision_factory = ModelRegistry::get_causal_factory(
      "test_dual_mode_decoder", "native", /*multimodal=*/true);
  ASSERT_TRUE(text_factory);
  ASSERT_TRUE(vision_factory);
  const ModelContext context;
  auto text = text_factory(context);
  auto vision = vision_factory(context);
  EXPECT_TRUE(text->supports_tensor_weight_storage());
  ModelParams params(/*is_multimodal=*/true);
  params.embedding.input_embedding = torch::tensor({{1.0f}, {2.0f}, {3.0f}});
  const auto encoded = vision->encode(params);
  EXPECT_TRUE(
      torch::equal(std::get<torch::Tensor>(encoded.at("image|embedding")),
                   params.embedding.input_embedding));
  const auto embeddings =
      vision->get_input_embeddings(torch::tensor({2, 0}), params);
  EXPECT_TRUE(torch::equal(embeddings, torch::tensor({{3.0f}, {1.0f}})));
  EXPECT_TRUE(torch::equal(vision->pooler(embeddings, torch::tensor({1})),
                           torch::tensor({{1.0f}})));
  EXPECT_FALSE(vision->supports_tensor_weight_storage());
  EXPECT_TRUE(vision->weight_parameters().empty());
}

TEST(CausalLMImplTest, MultimodalAdapterSkipsExpertMigrationHooks) {
  CausalLMImpl<VisionDecoder> vision(VisionDecoder(ModelContext{}),
                                     torch::TensorOptions{});
  EXPECT_FALSE(vision.model().supports_eplb());
  vision.model().start_expert_weight_transfer(/*layer_id=*/1);
  EXPECT_TRUE(vision.model().last_prepare_expert_weight_ok(/*layer_id=*/1));
}

TEST(CausalLMWeightStorageTest, ReturnsLiveNestedModuleParameters) {
  class NativeModel : public TwoArgLogitsModel, public torch::nn::Module {};
  auto model = std::make_shared<NativeModel>();
  auto projection = model->register_module(
      "projection",
      torch::nn::Linear(torch::nn::LinearOptions(3, 1).bias(false)));
  CausalLMImpl<std::shared_ptr<NativeModel>> lm(model, torch::TensorOptions());

  ASSERT_TRUE(lm.supports_tensor_weight_storage());
  auto weights = lm.weight_parameters();
  ASSERT_EQ(weights.size(), 1);
  auto replacement = torch::ones({1, 3});
  weights.front().set_data(replacement);
  EXPECT_EQ(projection->weight.data_ptr(), replacement.data_ptr());
  EXPECT_EQ(projection->forward(torch::ones({1, 3})).item<float>(), 3.0f);
}

TEST(CausalLMImplTest, OnlyExplicitExpertMigrationSupportEnablesEplb) {
  class MigratingModel : public TwoArgLogitsModel {
   public:
    MigratingModel*& model() { return decoder_; }
    bool supports_eplb() const { return true; }

   private:
    MigratingModel* decoder_ = this;
  };
  const auto options = torch::TensorOptions().device(torch::kCPU);
  CausalLMImpl<std::shared_ptr<TwoArgLogitsModel>> plain(
      std::make_shared<TwoArgLogitsModel>(), options);
  CausalLMImpl<std::shared_ptr<MigratingModel>> migrating(
      std::make_shared<MigratingModel>(), options);
  EXPECT_FALSE(plain.model().supports_eplb());
  EXPECT_TRUE(migrating.model().supports_eplb());
}

class CausalLMImplLogitsWithHiddenTest : public ::testing::Test {
 protected:
  CausalLMImpl<std::shared_ptr<TwoArgLogitsModel>> lm_{
      std::make_shared<TwoArgLogitsModel>(),
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)};

  torch::Tensor make_hidden() {
    return torch::arange(0, 12, torch::TensorOptions().dtype(torch::kFloat32))
        .reshape({4, 3});
  }
};

TEST_F(CausalLMImplLogitsWithHiddenTest,
       GathersSelectedHiddenWhenModelLacksFusedVariant) {
  torch::Tensor hidden = make_hidden();
  torch::Tensor idxes =
      torch::tensor({3, 0}, torch::TensorOptions().dtype(torch::kInt32));

  torch::Tensor out_hidden;
  torch::Tensor logits = lm_.logits(hidden, idxes, out_hidden);

  torch::Tensor expected =
      hidden.index_select(/*dim=*/0, idxes.to(torch::kLong));
  EXPECT_TRUE(torch::equal(out_hidden, expected));
  EXPECT_TRUE(torch::equal(logits, lm_.logits(hidden, idxes)));
}

}  // namespace
}  // namespace xllm
