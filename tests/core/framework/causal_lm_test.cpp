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
#include <vector>

namespace xllm {
namespace {

class TwoArgLogitsModel {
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

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) {
    if (seleted_idxes.defined()) {
      return hidden_states.index_select(/*dim=*/0, seleted_idxes);
    }
    return hidden_states;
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

  void prepare_expert_weight(int32_t, const std::vector<int32_t>&) {}
  void update_expert_weight(int32_t) {}
};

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
    bool supports_eplb() const { return true; }
  };
  const auto options = torch::TensorOptions().device(torch::kCPU);
  CausalLMImpl<std::shared_ptr<TwoArgLogitsModel>> plain(
      std::make_shared<TwoArgLogitsModel>(), options);
  CausalLMImpl<std::shared_ptr<MigratingModel>> migrating(
      std::make_shared<MigratingModel>(), options);
  EXPECT_FALSE(plain.supports_eplb());
  EXPECT_TRUE(migrating.supports_eplb());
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
