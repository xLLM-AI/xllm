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

#include "models/llm/llm_model_base.h"
#include "models/model_registry.h"

namespace xllm {
namespace {

class TestDecoderImpl : public torch::nn::Module {
 public:
  explicit TestDecoderImpl(const ModelContext&) {}
  ModelOutput forward(const torch::Tensor&,
                      const torch::Tensor&,
                      std::vector<KVCache>&,
                      const ModelParams&) {
    return {};
  }
  layer::WordEmbedding get_word_embedding() { return nullptr; }
  void set_word_embedding(layer::WordEmbedding&) {}
  void load_state_dict(const StateDict&) {}
};
TORCH_MODULE(TestDecoder);

class TextDecoderImpl : public LlmForCausalLMImplBase<TestDecoder> {
 public:
  using LlmForCausalLMImplBase<TestDecoder>::LlmForCausalLMImplBase;
};
TORCH_MODULE(TextDecoder);

class VisionDecoderImpl final : public torch::nn::Module {
 public:
  static constexpr const char* kVisionWeightPrefix = "visual.";
  static constexpr const char* kLanguageWeightPrefix = "language.";
  explicit VisionDecoderImpl(const ModelContext& context) : decoder_(context) {
    register_parameter("vision_weight", torch::ones({1}));
  }
  TextDecoder& language_model() { return decoder_; }
  TestDecoderImpl& vision_model() { return decoder_->model(); }
  bool encoder_embedding_mode() const { return false; }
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
  TextDecoder decoder_;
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
  ModelContext context;
  context.set_encoder_embedding_mode(/*encoder_embedding_mode=*/true);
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
  ModelContext context;
  context.set_encoder_embedding_mode(/*encoder_embedding_mode=*/true);
  CausalLMImpl<VisionDecoder> vision(context);
  EXPECT_FALSE(vision.supports_eplb());
  vision.start_expert_weight_transfer(/*layer_id=*/1);
  EXPECT_TRUE(vision.last_prepare_expert_weight_ok(/*layer_id=*/1));
}

TEST(CausalLMWeightStorageTest, ReturnsLiveNestedModuleParameters) {
  ModelContext context;
  context.set_encoder_embedding_mode(/*encoder_embedding_mode=*/true);
  TextDecoder model(context);
  auto projection = model->register_module(
      "projection",
      torch::nn::Linear(torch::nn::LinearOptions(3, 1).bias(false)));
  CausalLMImpl<TextDecoder> lm(model, context);

  ASSERT_TRUE(lm.supports_tensor_weight_storage());
  auto weights = lm.weight_parameters();
  ASSERT_EQ(weights.size(), 1);
  auto replacement = torch::ones({1, 3});
  weights.front().set_data(replacement);
  EXPECT_EQ(projection->weight.data_ptr(), replacement.data_ptr());
  EXPECT_EQ(projection->forward(torch::ones({1, 3})).item<float>(), 3.0f);
}

TEST(CausalLMImplTest, OnlyExplicitExpertMigrationSupportEnablesEplb) {
  class MigratingModel : public TextDecoderImpl {
   public:
    using TextDecoderImpl::TextDecoderImpl;
    bool supports_eplb() const { return true; }
  };
  ModelContext context;
  context.set_encoder_embedding_mode(/*encoder_embedding_mode=*/true);
  CausalLMImpl<TextDecoder> plain(context);
  CausalLMImpl<std::shared_ptr<MigratingModel>> migrating(
      std::make_shared<MigratingModel>(context), context);
  EXPECT_FALSE(plain.supports_eplb());
  EXPECT_TRUE(migrating.supports_eplb());
}

}  // namespace
}  // namespace xllm
