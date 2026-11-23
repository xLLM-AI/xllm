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

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "core/framework/tokenizer/fast_tokenizer.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/framework/tokenizer/tokenizer_factory.h"
#include "core/util/hash_util.h"
#include "core/util/scope_guard.h"
#include "processors/cacheable_multimodal_processor.h"
#include "processors/multimodal_processor_pipeline.h"
#include "processors/qwen3_vl_prompt_processor.h"
#include "processors/text_prompt_processor.h"

namespace xllm {
namespace {

class FixedTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* ids,
              bool /*add_special_tokens*/) const override {
    *ids = {17, 18};
    return true;
  }
  std::optional<int32_t> token_to_id(
      const std::string_view& token) const override {
    return token == "<pad>" ? std::optional<int32_t>(0) : std::nullopt;
  }
};

TEST(MultimodalProcessorTest, PaddingIsSelectedPerProcessor) {
  ModelArgs args;
  args.vision_start_token_id(10);
  args.vision_end_token_id(11);
  args.image_token_id(12);
  args.video_token_id(13);
  TokenizerArgs tokenizer_args;
  tokenizer_args.pad_token("<pad>");
  auto tokenizer = std::make_shared<FixedTokenizer>();
  MultimodalProcessor<Qwen3VLPromptProcessor> unpadded(
      args, tokenizer, tokenizer_args);
  MultimodalProcessor<Qwen3VLPromptProcessor> padded(
      args, tokenizer, tokenizer_args, 4);
  MultimodalProcessor<Qwen3VLPromptProcessor> shorter(
      args, tokenizer, tokenizer_args, 1);
  std::string prompt = "hello";
  MMData data(MMType::NONE, MMItemVec{});
  std::vector<int32_t> ids;
  ASSERT_TRUE(padded.process_prompt(prompt, data, ids));
  EXPECT_EQ(ids, (std::vector<int32_t>{0, 0, 17, 18}));
  ASSERT_TRUE(unpadded.process_prompt(prompt, data, ids));
  EXPECT_EQ(ids, (std::vector<int32_t>{17, 18}));
  ASSERT_TRUE(shorter.process_prompt(prompt, data, ids));
  EXPECT_EQ(ids, (std::vector<int32_t>{17, 18}));
}

TEST(MultimodalProcessorTest, TextModelUsesTokenizerWithoutVisualSpans) {
  MultimodalProcessor<TextPromptProcessor> processor(
      ModelArgs{}, std::make_shared<FixedTokenizer>(), TokenizerArgs{});
  EXPECT_FALSE(processor.supports_multimodal());
  std::string prompt = "hello";
  MMData data(MMType::NONE, MMItemVec{});
  std::vector<int32_t> ids;
  ASSERT_TRUE(processor.process_prompt(prompt, data, ids));
  EXPECT_EQ(prompt, "hello");
  EXPECT_EQ(ids, (std::vector<int32_t>{17, 18}));

  MMData image_data(MMType::IMAGE, MMItemVec{MMDataItem(MMType::IMAGE)});
  EXPECT_FALSE(processor.process_prompt(prompt, image_data, ids));
}

TEST(MultimodalProcessorTest, SuppliedTextTokensAreNotEncodedAgain) {
  MultimodalProcessor<TextPromptProcessor> processor(
      ModelArgs{}, std::make_shared<FixedTokenizer>(), TokenizerArgs{});
  MMData data;
  std::vector<int32_t> tokens{29, 30};
  ASSERT_TRUE(processor.process_prompt_tokens(data, tokens));
  EXPECT_EQ(tokens, (std::vector<int32_t>{29, 30}));
}

TEST(MultimodalProcessorTest, FastokensPreservesQwenImageAndVideoSpans) {
  const auto path =
      std::filesystem::temp_directory_path() /
      ("xllm-vlm-fastokens-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".json");
  ScopeGuard cleanup([&path] {
    std::error_code error;
    std::filesystem::remove(path, error);
  });

  // Give each frame timestamp a single ID so the gaps in the video mask
  // can be checked independently of the tokenizer implementation.
  auto json = nlohmann::json::parse(R"({
    "version":"1.0",
    "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}
  })");
  const std::vector<std::string> tokens = {"<|vision_start|>",
                                           "<|vision_end|>",
                                           "<|image_pad|>",
                                           "<|video_pad|>",
                                           "<0.0 seconds>",
                                           "<1.0 seconds>"};
  for (size_t i = 0; i < tokens.size(); ++i) {
    json["added_tokens"].push_back({{"id", i + 3},
                                    {"content", tokens[i]},
                                    {"single_word", false},
                                    {"lstrip", false},
                                    {"rstrip", false},
                                    {"normalized", false},
                                    {"special", i < 4}});
  }

  ModelArgs model;
  model.vision_start_token_id(3)
      .vision_end_token_id(4)
      .image_token_id(5)
      .video_token_id(6)
      .mm_image_merge_size(1)
      .mm_temporal_patch_size(1);
  TokenizerArgs args;
  args.tokenizer_type("fast").vocab_file(path.string());
  // Whitespace is unsupported by Fastokens and selects the HF fallback.
  for (bool use_whitespace : {false, true}) {
    SCOPED_TRACE(use_whitespace);
    if (use_whitespace) {
      json["pre_tokenizer"] = {{"type", "Whitespace"}};
    }
    ASSERT_TRUE(std::ofstream(path) << json);
    auto tokenizer =
        TokenizerFactory::create_tokenizer(path.parent_path().string(), args);
    MultimodalProcessor<Qwen3VLPromptProcessor> processor(
        model, tokenizer->clone(), args);
    VideoMetadata metadata;
    metadata.timestamps = {0.0, 1.0};
    MMData data(
        MMType::IMAGE | MMType::VIDEO,
        MMItemVec{
            MMDataItem(MMType::IMAGE,
                       MMDict{{"image_grid_thw", torch::tensor({{1, 1, 2}})}}),
            MMDataItem(MMType::VIDEO,
                       MMDict{{"video_grid_thw", torch::tensor({{2, 1, 1}})}},
                       metadata)});
    std::string prompt =
        "ab<|vision_start|><|image_pad|><|vision_end|>"
        "<|vision_start|><|video_pad|><|vision_end|>ab";
    std::vector<int32_t> ids;
    ASSERT_TRUE(processor.process_prompt(
        prompt, data, ids, /*add_special_tokens=*/false));
    EXPECT_EQ(ids,
              (std::vector<int32_t>{2, 3, 5, 5, 4, 7, 3, 6, 4, 8, 3, 6, 4, 2}));
    const auto& items = data.items<MMItemVec>();
    ASSERT_EQ(items.size(), 2);
    EXPECT_EQ(items[0].state().token_pos().offset, 2);
    EXPECT_EQ(items[0].state().token_pos().length, 2);
    const auto& video = items[1].state();
    EXPECT_EQ(video.token_pos().offset, 7);
    EXPECT_EQ(video.token_pos().length, 5);
    EXPECT_EQ(video.mm_token_num(), 2);
    EXPECT_TRUE(torch::equal(
        video.mm_token_mask(),
        torch::tensor({true, false, false, false, true}, torch::kBool)));
  }
}

TEST(MultimodalProcessorTest, SuppliedVisualTokensPopulateMatchingSpans) {
  ModelArgs args;
  args.vision_start_token_id(10)
      .vision_end_token_id(11)
      .image_token_id(12)
      .video_token_id(13)
      .mm_image_merge_size(1);
  MultimodalProcessor<Qwen3VLPromptProcessor> processor(
      args, std::make_shared<FixedTokenizer>(), TokenizerArgs{});
  MMData data(MMType::IMAGE,
              MMItemVec{MMDataItem(
                  MMType::IMAGE,
                  MMDict{{"image_grid_thw", torch::tensor({{1, 2, 2}})}})});
  std::vector<int32_t> tokens{42, 10, 12, 12, 12, 12, 11, 43};
  ASSERT_TRUE(processor.process_prompt_tokens(data, tokens));
  const auto& state = data.items<MMItemVec>()[0].state();
  EXPECT_EQ(state.token_pos().offset, 2);
  EXPECT_EQ(state.token_pos().length, 4);
  EXPECT_EQ(state.mm_token_num(), 4);
}

TEST(MultimodalProcessorTest,
     SuppliedVisualTokensRejectMissingMarkersAndWrongGrid) {
  ModelArgs args;
  args.vision_start_token_id(10)
      .vision_end_token_id(11)
      .image_token_id(12)
      .video_token_id(13)
      .mm_image_merge_size(1);
  MultimodalProcessor<Qwen3VLPromptProcessor> processor(
      args, std::make_shared<FixedTokenizer>(), TokenizerArgs{});
  const std::vector<std::vector<int32_t>> invalid_inputs{
      {10, 12, 12},
      {10, 12, 11},
      {12, 10, 12, 12, 12, 12, 11},
      {10, 13, 13, 13, 13, 11}};
  for (std::vector<int32_t> tokens : invalid_inputs) {
    MMData data(MMType::IMAGE,
                MMItemVec{MMDataItem(
                    MMType::IMAGE,
                    MMDict{{"image_grid_thw", torch::tensor({{1, 2, 2}})}})});
    EXPECT_FALSE(processor.process_prompt_tokens(data, tokens));
  }
}

class SpecialTokenTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* tokens,
              bool add_special_tokens) const override {
    *tokens = add_special_tokens ? std::vector<int32_t>{1, 2, 3}
                                 : std::vector<int32_t>{2, 3};
    return true;
  }
};

TEST(MultimodalProcessorTest, PromptEncodingHonorsSpecialTokenOption) {
  MultimodalProcessor<TextPromptProcessor> processor(
      ModelArgs{}, std::make_shared<SpecialTokenTokenizer>(), TokenizerArgs{});
  std::string prompt = "hello";
  MMData data;
  std::vector<int32_t> tokens;
  ASSERT_TRUE(processor.process_prompt(prompt,
                                       data,
                                       tokens,
                                       /*add_special_tokens=*/false));
  EXPECT_EQ(tokens, (std::vector<int32_t>{2, 3}));
  ASSERT_TRUE(processor.process_prompt(prompt,
                                       data,
                                       tokens,
                                       /*add_special_tokens=*/true));
  EXPECT_EQ(tokens, (std::vector<int32_t>{1, 2, 3}));
}

class CountingImageProcessor final : public ImageProcessor {
 public:
  explicit CountingImageProcessor(const ModelArgs&) {}
  bool process(const std::vector<torch::Tensor>& images,
               std::vector<MMDataItem>& output_items) const override {
    processed_images += images.size();
    output_items.reserve(images.size());
    for (const torch::Tensor& image : images) {
      output_items.emplace_back(MMType::IMAGE, MMDict{{"pixel_values", image}});
    }
    return true;
  }
  static inline size_t processed_images = 0;
};

TEST(MultimodalProcessorTest, CacheRestoresMixedHitsAndMissesInInputOrder) {
  using Pipeline =
      MultimodalProcessor<Qwen3VLPromptProcessor, CountingImageProcessor>;
  CountingImageProcessor::processed_images = 0;
  CacheableMultimodalProcessor processor(
      std::make_unique<Pipeline>(
          ModelArgs{}, std::make_shared<FixedTokenizer>(), TokenizerArgs{}),
      4);
  EXPECT_TRUE(processor.supports_multimodal());
  MMInputItem first;
  first.type = MMType::IMAGE;
  first.hash_key = hash_string(/*value=*/"first", /*seed=*/0);
  first.decode_image = torch::ones({3, 2, 2});
  MMInputItem second;
  second.type = MMType::IMAGE;
  second.hash_key = hash_string(/*value=*/"second", /*seed=*/0);
  second.decode_image = torch::zeros({3, 2, 2});
  MMData output;
  ASSERT_TRUE(processor.process_multimodal(MMInput({first}), output));
  EXPECT_EQ(CountingImageProcessor::processed_images, 1u);
  ASSERT_TRUE(processor.process_multimodal(MMInput({second, first}), output));
  EXPECT_EQ(CountingImageProcessor::processed_images, 2u);
  const MMItemVec& items = output.items<MMItemVec>();
  ASSERT_EQ(items.size(), 2u);
  EXPECT_EQ(items[0].state().schedule_data().key, second.hash_key.value());
  EXPECT_EQ(items[1].state().schedule_data().key, first.hash_key.value());
  EXPECT_TRUE(
      torch::equal(std::get<torch::Tensor>(items[0].data().at("pixel_values")),
                   second.decode_image));
  EXPECT_TRUE(
      torch::equal(std::get<torch::Tensor>(items[1].data().at("pixel_values")),
                   first.decode_image));
  ASSERT_TRUE(processor.process_multimodal(MMInput({first, second}), output));
  EXPECT_EQ(CountingImageProcessor::processed_images, 2u);
}

class RewritingPromptProcessor final : public PromptProcessor {
 public:
  explicit RewritingPromptProcessor(const ModelArgs& /*model_args*/) {}
  bool process(std::string& prompt, const MMData& /*mm_data*/) override {
    if (prompt == "reject") {
      return false;
    }
    prompt.insert(0, "changed:");
    return true;
  }
  bool find_mm_spans(const std::vector<int32_t>& /*tokens*/,
                     MMData& data) override {
    data = MMData(/*type=*/MMType::IMAGE,
                  MMItemVec{MMDataItem(/*type=*/MMType::IMAGE)});
    return true;
  }
};

TEST(MultimodalProcessorTest, BatchPreservesPreparationPaddingAndSpanResults) {
  TokenizerArgs args;
  args.pad_token("<pad>");
  MultimodalProcessor<RewritingPromptProcessor> processor(
      ModelArgs{}, std::make_shared<FixedTokenizer>(), args, 4);
  std::vector<std::string> prompts = {"a", "reject", "b"};
  std::vector<MMData> data(prompts.size());
  std::vector<std::vector<int32_t>> tokens;
  const auto processed = processor.process_prompts(prompts, data, tokens);
  EXPECT_EQ(processed, (std::vector<bool>{true, false, true}));
  EXPECT_EQ(prompts,
            (std::vector<std::string>{"changed:a", "reject", "changed:b"}));
  EXPECT_EQ(
      tokens,
      (std::vector<std::vector<int32_t>>{{0, 0, 17, 18}, {}, {0, 0, 17, 18}}));
  EXPECT_TRUE(data[0].has(MMType::IMAGE));
  EXPECT_TRUE(data[1].empty());
  EXPECT_TRUE(data[2].has(MMType::IMAGE));
}

TEST(MultimodalProcessorTest, BatchMatchesRealFastTokenizerSingleProcessing) {
  const auto directory =
      std::filesystem::temp_directory_path() /
      ("xllm-vlm-batch-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(directory);
  ScopeGuard cleanup([&directory] {
    std::error_code error;
    std::filesystem::remove_all(directory, error);
  });
  const auto file = directory / "tokenizer.json";
  {
    std::ofstream output(file);
    output << R"({"version":"1.0","truncation":null,"padding":null,
      "added_tokens":[],"normalizer":null,
      "pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,
      "model":{"type":"WordLevel","vocab":{"<pad>":0,"<unk>":1,"<s>":2,"</s>":3,"hello":4,"world":5,"中文":6},"unk_token":"<unk>"}})";
    ASSERT_TRUE(output.good());
  }
  TokenizerArgs args;
  args.vocab_file(file.string())
      .add_bos_token(true)
      .bos_token("<s>")
      .add_eos_token(true)
      .eos_token("</s>")
      .pad_token("<pad>");
  auto tokenizer = std::make_shared<FastTokenizer>(args);
  MultimodalProcessor<TextPromptProcessor> processor(
      ModelArgs{}, tokenizer, args, 6);
  const std::vector<std::string> inputs = {
      "hello", "hello world", "中文 world"};
  for (const bool add_special_tokens : {false, true}) {
    std::vector<std::vector<int32_t>> expected;
    expected.reserve(inputs.size());
    for (std::string prompt : inputs) {
      MMData data;
      std::vector<int32_t> tokens;
      ASSERT_TRUE(
          processor.process_prompt(prompt, data, tokens, add_special_tokens));
      expected.emplace_back(std::move(tokens));
    }
    auto prompts = inputs;
    std::vector<MMData> data(prompts.size());
    std::vector<std::vector<int32_t>> actual;
    EXPECT_EQ(
        processor.process_prompts(prompts, data, actual, add_special_tokens),
        (std::vector<bool>{true, true, true}));
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(prompts, inputs);
  }
}

}  // namespace
}  // namespace xllm
