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

#include "framework/request/llm_request_factory.h"

#include <butil/base64.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "api_service/call.h"
#include "chat.pb.h"
#include "common/options.h"
#include "common/rate_limiter.h"
#include "core/common/message.h"
#include "core/common/types.h"
#include "core/framework/chat_template/deepseek_v41_chat_template.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/kv_cache/prefix/block_hasher.h"
#include "framework/chat_template/chat_template_factory.h"
#include "framework/chat_template/rust_chat_template.h"
#include "framework/model/model_args.h"
#include "framework/request/request_params.h"
#include "framework/tokenizer/tokenizer_args.h"
#include "multimodal.pb.h"
#include "processors/cacheable_multimodal_processor.h"
#include "processors/deepseek_v41_processor.h"
#include "processors/multimodal_processor_pipeline.h"
#include "processors/text_prompt_processor.h"
#include "tests/core/framework/request/request_factory_test_utils.h"
#include "util/scope_guard.h"
#include "xllm/processors/multimodal_processor.h"

namespace xllm {
namespace {

using test::CallbackCapture;
using test::FakeTokenizer;
using test::make_capture_callback;

// Fake multimodal processor that lets tests drive process_prompt success and
// the tokens it emits, without pulling in any real vision/audio pipeline.
class FakeProcessor final : public MultimodalProcessorBase {
 public:
  FakeProcessor() = default;

  bool process_prompt(std::string& /*prompt*/,
                      MMData& mm_data,
                      std::vector<int32_t>& token_ids,
                      bool add_special_tokens = true) override {
    last_add_special_tokens_ = add_special_tokens;
    last_multimodal_type_ = mm_data.type();
    if (!process_prompt_succeed_) {
      return false;
    }
    token_ids = prompt_tokens_;
    return true;
  }

  bool process_prompt_tokens(MMData& /*mm_data*/,
                             std::vector<int32_t>& /*token_ids*/) override {
    return process_prompt_succeed_;
  }

  bool process_multimodal(const MMInput& /*inputs*/,
                          MMData& data) const override {
    data = processed_data_;
    return process_multimodal_succeed_;
  }

  void set_process_prompt_succeed(bool succeed) {
    process_prompt_succeed_ = succeed;
  }

  void set_prompt_tokens(std::vector<int32_t> tokens) {
    prompt_tokens_ = std::move(tokens);
  }

  void set_processed_data(MMData data) { processed_data_ = std::move(data); }
  bool last_add_special_tokens() const { return last_add_special_tokens_; }
  uint32_t last_multimodal_type() const { return last_multimodal_type_; }

 private:
  bool process_prompt_succeed_ = true;
  bool process_multimodal_succeed_ = true;
  std::vector<int32_t> prompt_tokens_{1, 2, 3};
  MMData processed_data_;
  bool last_add_special_tokens_ = true;
  uint32_t last_multimodal_type_ = static_cast<uint32_t>(MMType::NONE);
};

class DisconnectableCall final : public Call {
 public:
  explicit DisconnectableCall(brpc::Controller* controller)
      : Call(controller) {}
  bool is_disconnected() const override { return disconnected_; }
  void disconnect() { disconnected_ = true; }

 private:
  bool disconnected_ = false;
};

class FakeChatTemplate final : public ChatTemplate {
 public:
  std::optional<std::string> apply(
      const ChatMessages& messages) const override {
    return apply(messages, {}, {});
  }

  std::optional<std::string> apply(
      const ChatMessages& /*messages*/,
      const std::vector<xllm::JsonTool>& /*json_tools*/,
      const nlohmann::ordered_json& /*chat_template_kwargs*/) const override {
    if (!succeed_) {
      return std::nullopt;
    }
    return rendered_prompt_;
  }

  void set_succeed(bool succeed) { succeed_ = succeed; }

 private:
  bool succeed_ = true;
  std::string rendered_prompt_ = "rendered prompt";
};

class LLMRequestFactoryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Simulate the caller (service entry) having acquired a rate-limit slot.
    rate_limiter_.is_limited();
    ASSERT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
  }

  void TearDown() override {
    ServiceConfig::get_instance().enable_json_object_output(
        previous_json_object_output_);
  }

  std::unique_ptr<LLMRequestFactory> make_factory(int32_t vocab_size = 1000,
                                                  int32_t max_position = 2048) {
    processor_ = std::make_unique<FakeProcessor>();
    chat_template_ = std::make_unique<FakeChatTemplate>();
    tokenizer_ = std::make_unique<FakeTokenizer>(vocab_size);
    model_args_.vocab_size(vocab_size)
        .max_position_embeddings(max_position)
        .eos_token_id(-1);
    // enable_chunked_prefill defaults true; keep it so the prompt length limit
    // is exactly max_position_embeddings.
    options_.enable_service_routing(false).num_speculative_tokens(0);
    return std::make_unique<LLMRequestFactory>(processor_.get(),
                                               chat_template_.get(),
                                               tokenizer_.get(),
                                               &model_args_,
                                               &options_,
                                               &rate_limiter_);
  }

  std::unique_ptr<FakeProcessor> processor_;
  std::unique_ptr<FakeChatTemplate> chat_template_;
  std::unique_ptr<FakeTokenizer> tokenizer_;
  ModelArgs model_args_;
  Options options_;
  RateLimiter rate_limiter_{/*max_concurrent_requests=*/0};

 private:
  const bool previous_json_object_output_ =
      ServiceConfig::get_instance().enable_json_object_output();
};

TEST_F(LLMRequestFactoryTest,
       RejectsEmptyPromptAndMmDataReleasesRateLimitSlot) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"",
                                 /*mm_data=*/MMData{},
                                 sp,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.called);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Prompt is empty");
  // The factory must release the rate-limit slot on every early return.
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, FailsWhenProcessPromptFails) {
  auto factory = make_factory();
  processor_->set_process_prompt_succeed(false);
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"describe this",
                                 /*mm_data=*/MMData{},
                                 sp,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Failed to process prompt.");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RejectsPromptLongerThanContext) {
  auto factory = make_factory(/*vocab_size=*/1000, /*max_position=*/8);
  processor_->set_prompt_tokens(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8});
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"describe this",
                                 /*mm_data=*/MMData{},
                                 sp,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->message(), "Prompt is too long");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, FailsWhenStopSequenceEncodingFails) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.stop = std::vector<std::string>{"FAIL-STOP"};

  auto request = factory->create(/*prompt=*/"describe this",
                                 /*mm_data=*/MMData{},
                                 sp,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->message(), "Failed to encode stop sequence");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       CreatesRequestForValidPromptAndKeepsRateLimitSlot) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.request_id = "req-1";
  sp.max_tokens = 16;

  auto request = factory->create(/*prompt=*/"describe this",
                                 /*mm_data=*/MMData{},
                                 sp,
                                 make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  // On success the slot stays held; it is later released when the request is
  // completed/destroyed by the scheduler, not by the factory.
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, RetainsFirstTokenUsingInstanceOptions) {
  DisaggPDConfig& config = DisaggPDConfig::get_instance();
  const bool previous_enabled = config.enable_disagg_pd();
  ScopeGuard restore([&] { config.enable_disagg_pd(previous_enabled); });
  auto factory = make_factory();
  rate_limiter_.decrease_one_request();

  for (const bool enabled : {false, true}) {
    for (const bool global_enabled : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "instance=" << enabled << ", global=" << global_enabled);
      options_.enable_disagg_pd(enabled).enable_schedule_overlap(false);
      config.enable_disagg_pd(!enabled);
      RequestParams params;
      params.logprobs = true;
      params.top_logprobs = 2;
      CallbackCapture capture;
      ASSERT_TRUE(rate_limiter_.acquire().ok());
      auto request = factory->create(
          "describe this", MMData{}, params, make_capture_callback(&capture));
      ASSERT_NE(request, nullptr);
      EXPECT_FALSE(capture.called);

      options_.enable_disagg_pd(!enabled);
      config.enable_disagg_pd(global_enabled);
      Sequence& sequence = *request->sequences().front();
      sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
      std::vector<int64_t> top_tokens = {10, 11};
      std::vector<float> top_logprobs = {-0.25F, -1.5F};
      Token first_token(10);
      first_token.logprob = -0.25F;
      first_token.top_tokens = top_tokens;
      first_token.top_logprobs = top_logprobs;
      sequence.append_token(first_token);
      sequence.append_token(Token(12));

      ASSERT_EQ(sequence.first_token().has_value(), enabled);
      if (enabled) {
        const RemoteToken& retained = sequence.first_token().value();
        EXPECT_EQ(retained.token_id, 10);
        ASSERT_TRUE(retained.token_logprob.has_value());
        EXPECT_FLOAT_EQ(retained.token_logprob.value(), -0.25F);
        EXPECT_EQ(retained.token_top_tokens, top_tokens);
        EXPECT_EQ(retained.token_top_logprobs, top_logprobs);
      }
      request.reset();
      EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
    }
  }
}

TEST_F(LLMRequestFactoryTest, EmbeddingOutputLayoutUsesRequestInstanceTask) {
  ModelConfig& config = ModelConfig::get_instance();
  const std::string previous_task = config.task();
  ScopeGuard restore([&] { config.task(previous_task); });
  auto factory = make_factory();
  rate_limiter_.decrease_one_request();

  MMItemVec items;
  items.reserve(2);
  for (size_t index = 0; index < 2; ++index) {
    MMDataItem item(MMType::IMAGE);
    for (uint8_t& byte :
         item.mutable_state().mutable_schedule_data().key.data) {
      byte = static_cast<uint8_t>(0x11 * (index + 1));
    }
    items.emplace_back(std::move(item));
  }
  const MMData mm_data(MMType::IMAGE, items);

  struct TestCase {
    const char* task;
    const char* other_task;
    EmbeddingOutputLayout layout;
    std::vector<torch::Tensor> embeddings;
    std::vector<std::string> hash_keys;
  };
  const std::vector<TestCase> cases = {
      {"embed",
       "mm_embed",
       EmbeddingOutputLayout::PER_SEQUENCE,
       {torch::ones({3, 4})},
       {""}},
      {"mm_embed",
       "embed",
       EmbeddingOutputLayout::PER_ITEM,
       {torch::ones({1, 4}), torch::full({2, 4}, 2.0F)},
       {std::string(32, '1'), std::string(32, '2')}},
  };
  for (const TestCase& test_case : cases) {
    for (const std::string output_global_task : {"embed", "mm_embed"}) {
      SCOPED_TRACE(::testing::Message()
                   << "instance=" << test_case.task
                   << ", output_global=" << output_global_task);
      options_.task_type(test_case.task);
      config.task(test_case.other_task);
      RequestParams params;
      params.is_embeddings = true;
      params.max_tokens = 1;
      params.n = 2;
      CallbackCapture capture;
      ASSERT_TRUE(rate_limiter_.acquire().ok());

      auto request = factory->create(
          "describe this", mm_data, params, make_capture_callback(&capture));

      ASSERT_NE(request, nullptr);
      EXPECT_FALSE(capture.called);
      EXPECT_EQ(request->state().embedding_output_layout, test_case.layout);
      ASSERT_EQ(request->sequences().size(), 1U);

      options_.task_type(test_case.other_task);
      config.task(output_global_task);
      ASSERT_TRUE(request->expand_sequences(/*share_prefix=*/false));
      ASSERT_EQ(request->sequences().size(), 2U);
      for (const auto& sequence : request->sequences()) {
        EXPECT_EQ(sequence->embedding_output_layout(), test_case.layout);
        sequence->update_mm_embeddings(test_case.embeddings);
        const SequenceOutput output = sequence->generate_output(*tokenizer_);
        ASSERT_TRUE(output.mm_embeddings.has_value());
        ASSERT_EQ(output.mm_embeddings->size(), test_case.embeddings.size());
        for (size_t index = 0; index < test_case.embeddings.size(); ++index) {
          EXPECT_TRUE(output.mm_embeddings->at(index).embedding.equal(
              test_case.embeddings[index]));
          EXPECT_EQ(output.mm_embeddings->at(index).hash_key,
                    test_case.hash_keys[index]);
        }
      }
      request.reset();
      EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
    }
  }
}

TEST_F(LLMRequestFactoryTest,
       InstanceJsonObjectOptionEnablesGrammarValidation) {
  ServiceConfig::get_instance().enable_json_object_output(false);
  options_.enable_json_object_output(true);
  auto factory = make_factory();
  CallbackCapture capture;
  proto::MMChatRequest rpc_request;
  rpc_request.mutable_response_format()->set_type("json_object");
  RequestParams sp(rpc_request, "", "");

  auto request = factory->create("describe this",
                                 /*prompt_tokens=*/std::nullopt,
                                 MMData{},
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture),
                                 ChatTemplateGenerationMode::UNKNOWN);

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(
      capture.status->message(),
      "JSON object constraint requires a recognizable chat generation mode");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       InstanceJsonObjectOptionDisablesGrammarValidation) {
  ServiceConfig::get_instance().enable_json_object_output(true);
  options_.enable_json_object_output(false);
  auto factory = make_factory();
  CallbackCapture capture;
  proto::MMChatRequest rpc_request;
  rpc_request.mutable_response_format()->set_type("json_object");
  RequestParams sp(rpc_request, "", "");

  auto request = factory->create("describe this",
                                 /*prompt_tokens=*/std::nullopt,
                                 MMData{},
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture),
                                 ChatTemplateGenerationMode::UNKNOWN);

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_FALSE(request->state().sampling_param.json_object);
  EXPECT_EQ(request->state().json_object_grammar, nullptr);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, MtpAcceptsMinimumLengthWithOverlap) {
  auto factory = make_factory();
  options_.enable_schedule_overlap(true)
      .num_speculative_tokens(4)
      .speculative_algorithm("MTP");
  CallbackCapture capture;
  RequestParams sp;
  sp.max_tokens = 64;
  sp.min_tokens = 32;

  auto request = factory->create(
      "describe this", MMData{}, sp, make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_EQ(request->state().sampling_param.min_tokens, 32U);
  EXPECT_TRUE(request->state().sampling_param.device_min_tokens);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, MtpAcceptsSamplingControlsWithOverlap) {
  auto factory = make_factory();
  options_.enable_schedule_overlap(true)
      .num_speculative_tokens(4)
      .speculative_algorithm("MTP");
  CallbackCapture capture;
  RequestParams sp;
  sp.max_tokens = 64;
  sp.min_tokens = 16;
  sp.seed = 42;
  sp.bad_words = {"bad"};
  sp.logit_bias = {{1, 2.0F}};
  sp.allowed_token_ids = std::vector<int32_t>{1, 2, 3};

  auto request = factory->create(
      "describe this", MMData{}, sp, make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  const auto& sampling = request->state().sampling_param;
  EXPECT_EQ(sampling.seed, 42);
  EXPECT_TRUE(sampling.device_min_tokens);
  EXPECT_FALSE(sampling.bad_words_token_ids.empty());
}

TEST_F(LLMRequestFactoryTest, SamplingControlsAreIndependentOfRuntimeOptions) {
  auto factory = make_factory();
  options_.enable_schedule_overlap(true)
      .num_speculative_tokens(4)
      .speculative_algorithm("DFlash");
  CallbackCapture capture;
  RequestParams sp;
  sp.max_tokens = 64;
  sp.min_tokens = 16;
  sp.seed = 42;
  sp.bad_words = {"bad"};
  sp.logit_bias = {{1, 2.0F}};
  sp.allowed_token_ids = std::vector<int32_t>{1, 2, 3};
  sp.logprobs = true;
  sp.top_logprobs = -1;

  auto request = factory->create(
      "describe this", MMData{}, sp, make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  const auto& sampling = request->state().sampling_param;
  EXPECT_EQ(sampling.seed, 42);
  EXPECT_EQ(sampling.min_tokens, 16U);
  EXPECT_TRUE(sampling.device_min_tokens);
  EXPECT_FALSE(sampling.bad_words_token_ids.empty());
  EXPECT_EQ(sampling.logit_bias.at(1), 2.0F);
  EXPECT_EQ(sampling.allowed_token_ids, sp.allowed_token_ids);
  EXPECT_EQ(sampling.top_logprobs, 1000);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, RuntimeOptionsDoNotBypassVocabularyValidation) {
  auto factory = make_factory();
  options_.enable_schedule_overlap(true).num_speculative_tokens(4);
  CallbackCapture capture;
  RequestParams sp;
  sp.seed = 42;
  sp.logit_bias = {{1000, 2.0F}};

  auto request = factory->create(
      "describe this", MMData{}, sp, make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(),
            "logit_bias token id is outside the model vocabulary");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

// Keep the checkpoint's image token, with each intervening text run represented
// by a single token. No model files are needed for the serving pipeline.
class ImageMarkerTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool /*add_special_tokens*/) const override {
    ids->clear();
    ids->reserve(text.size());
    std::string_view rest = text;
    while (!rest.empty()) {
      const size_t pos = rest.find(kDeepseekImagePlaceholder);
      if (pos != 0) {
        ids->emplace_back(42);
      }
      if (pos == std::string_view::npos) {
        break;
      }
      ids->emplace_back(129264);
      rest.remove_prefix(pos + kDeepseekImagePlaceholder.size());
    }
    return true;
  }
};

ImageURL solid_png(int64_t height, int64_t width, int64_t channel) {
  torch::Tensor image = torch::zeros({3, height, width}, torch::kFloat32);
  image.select(0, channel).fill_(1);
  std::string bytes;
  OpenCVImageEncoder encoder;
  EXPECT_TRUE(encoder.encode(image, bytes));
  std::string encoded;
  butil::Base64Encode(bytes, &encoded);
  return ImageURL{"data:image/png;base64," + encoded};
}

TEST_F(LLMRequestFactoryTest,
       DeepseekToolImagesStayAlignedThroughCacheAndChunking) {
  model_args_.model_type("deepseek_v41")
      .vocab_size(129280)
      .max_position_embeddings(2048)
      .eos_token_id(-1)
      .image_token_id(129264)
      .mm_image_patch_size(14)
      .mm_image_merge_size(3)
      .mm_image_max_tokens(1024);
  auto tokenizer = std::make_shared<ImageMarkerTokenizer>();
  auto chat_template =
      ChatTemplateFactory::create(TokenizerArgs{}, model_args_.model_type());
  CacheableMultimodalProcessor processor(
      std::make_unique<DeepseekV41MultimodalProcessor>(
          model_args_, tokenizer, TokenizerArgs{}),
      /*max_cache_items=*/2);
  LLMRequestFactory factory(&processor,
                            chat_template.get(),
                            tokenizer.get(),
                            &model_args_,
                            &options_,
                            &rate_limiter_);

  Message assistant("assistant", MMContentVec{});
  Message::ToolCall red;
  red.id = "red";
  red.function.name = "read";
  red.function.arguments = "{}";
  Message::ToolCall blue = red;
  blue.id = "blue";
  assistant.tool_calls = Message::ToolCallVec{red, blue};
  ChatMessages messages;
  messages.reserve(3);
  messages.emplace_back(std::move(assistant));
  messages.emplace_back(
      "tool",
      MMContentVec{{"text", "portrait"},
                   {"image_url", solid_png(84, 42, /*channel=*/2)}});
  messages.back().tool_call_id = "blue";
  messages.emplace_back(
      "tool",
      MMContentVec{{"text", "landscape"},
                   {"image_url", solid_png(42, 84, /*channel=*/0)}});
  messages.back().tool_call_id = "red";

  RequestParams params;
  params.max_tokens = 1;
  int32_t count = 0;
  ASSERT_TRUE(
      factory.count_chat_tokens(messages, params, MMInput{}, count).ok());
  CallbackCapture capture;
  auto request = factory.create(
      messages, params, MMInput{}, make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  const auto& tokens = request->state().prompt_tokens;
  EXPECT_EQ(count, tokens.size());
  EXPECT_EQ(count, 14);  // Three text runs and two image spans of 5 and 6.
  const std::string& prompt = request->state().prompt;
  EXPECT_LT(prompt.find("<tool_result>landscape\n\n<｜deepseek_image｜>"),
            prompt.find("<tool_result>portrait\n\n<｜deepseek_image｜>"));
  EXPECT_EQ(prompt.find("base64"), std::string::npos);
  MMData& data = request->state().mm_data;
  ASSERT_EQ(data.size(), 2U);
  const auto& items = data.items<MMItemVec>();
  EXPECT_EQ(items[0].state().token_pos().offset, 1);
  EXPECT_EQ(items[1].state().token_pos().offset, 7);
  EXPECT_NE(items[0].state().schedule_data().key,
            items[1].state().schedule_data().key);

  // Start in the first image and stop in the second. The encoder consumes
  // both complete images but only 3 + 2 rows belong to this prefill chunk.
  UpdateMMItemScheduleStateVisitor schedule(
      /*computed_token_num=*/3, /*q_seq_len=*/6, /*seq_idx=*/0);
  ASSERT_TRUE(data.foreach (schedule));
  ASSERT_EQ(schedule.mm_data_items_.size(), 2U);
  MMBatchData batch(
      {MMData(MMType::IMAGE, std::move(schedule.mm_data_items_))});
  EncoderInputGatherVisitor gather;
  ASSERT_TRUE(batch.foreach (gather));
  ASSERT_TRUE(gather.finish(batch));
  MMTokenNumVisitor lengths(MMType::IMAGE);
  ASSERT_TRUE(batch.foreach (lengths));
  EXPECT_EQ(lengths.token_nums(), (std::vector<int32_t>{5, 6}));
  const auto grid = batch.get<torch::Tensor>("image_grid_thw");
  const auto pixels = batch.get<torch::Tensor>("pixel_values");
  ASSERT_TRUE(grid && pixels);
  EXPECT_TRUE(
      grid->equal(torch::tensor({{1, 3, 6}, {1, 6, 3}}, torch::kInt64)));
  EXPECT_EQ(pixels->scalar_type(), torch::kBFloat16);
  EXPECT_EQ(pixels->sizes().vec(), (std::vector<int64_t>{36, 3, 14, 14}));
  EXPECT_EQ((*pixels)[0][0][0][0].item<float>(), 1.0f);
  EXPECT_EQ((*pixels)[18][0][0][0].item<float>(), -1.0f);

  const std::string key = get_embedding_key(MMType::IMAGE);
  const MMDict encoded{
      {key,
       std::vector<torch::Tensor>{torch::arange(5).view({5, 1}),
                                  torch::arange(5, 11).view({6, 1})}}};
  EncoderOutputScatterVisitor scatter(encoded);
  ASSERT_TRUE(batch.foreach (scatter));
  ASSERT_TRUE(scatter.finish());
  const std::array<int32_t, 1> seq_lens = {9};
  const std::array<int32_t, 2> offsets = {0, 6};
  EncoderEmbeddingGatherVisitor embeddings(
      torch::kCPU, MMType::IMAGE, seq_lens, offsets);
  ASSERT_TRUE(batch.foreach (embeddings));
  ASSERT_TRUE(embeddings.finish(batch));
  EXPECT_TRUE(
      batch.get<torch::Tensor>(key)->equal(torch::arange(2, 7).view({5, 1})));
  EXPECT_EQ(batch.get<torch::Tensor>("image|mask")->sum().item<int32_t>(), 5);

  // A different image with identical token IDs must invalidate the prefix
  // starting at the first block containing that image.
  std::vector<XXH3Key> prefix;
  extend_prefix_hashes(data,
                       tokens,
                       /*block_size=*/4,
                       prefix);
  MMData changed = data;
  changed.items<MMItemVec>()[1].mutable_state().mutable_schedule_data().key =
      items[0].state().schedule_data().key;
  std::vector<XXH3Key> updated;
  extend_prefix_hashes(changed,
                       tokens,
                       /*block_size=*/4,
                       updated);
  ASSERT_EQ(prefix.size(), 3U);
  ASSERT_EQ(updated.size(), 3U);
  EXPECT_EQ(prefix[0], updated[0]);
  EXPECT_NE(prefix[1], updated[1]);
  EXPECT_NE(prefix[2], updated[2]);
}

TEST(DeepseekV41ProcessorTest, ResizesWithinBudgetAndRejectsMissingImages) {
  ModelArgs model;
  model.image_token_id(129264)
      .mm_image_patch_size(14)
      .mm_image_merge_size(3)
      .mm_image_min_pixels(295936)
      .mm_image_max_tokens(1024);
  DeepseekV41ImageProcessor processor(model);
  MMItemVec items;
  ASSERT_TRUE(processor.process({torch::zeros({3, 1, 1}, torch::kUInt8),
                                 torch::zeros({3, 2048, 2048}, torch::kUInt8)},
                                items));
  ASSERT_EQ(items.size(), 2U);
  EXPECT_EQ(items[0].state().mm_token_num(), 184);
  EXPECT_EQ(items[1].state().mm_token_num(), 994);
  MMData data(MMType::IMAGE, std::move(items));
  DeepseekV41PromptProcessor prompt_processor(model);
  std::string prompt(kDeepseekImagePlaceholder);
  EXPECT_FALSE(prompt_processor.process(prompt, data));
  EXPECT_FALSE(prompt_processor.process(prompt, MMData{}));
}

TEST_F(LLMRequestFactoryTest, OfflinePromptSkipsTemplateAndPreservesMedia) {
  auto factory = make_factory();
  chat_template_->set_succeed(false);
  processor_->set_processed_data(
      MMData(MMType::IMAGE, MMItemVec{MMDataItem(MMType::IMAGE)}));
  MMInputItem image;
  image.type = MMType::IMAGE;
  image.decode_image = torch::ones({3, 2, 2});
  MMContentVec parts;
  parts.emplace_back("text", "<image>");
  parts.emplace_back("image_url", ImageURL{"image.png"});
  parts.emplace_back("text", "describe it");
  const std::vector<Message> messages{Message("user", std::move(parts))};
  CallbackCapture capture;
  auto request =
      factory->create(messages,
                      RequestParams{},
                      MMInput({image}),
                      make_capture_callback(&capture),
                      LLMRequestFactory::extract_offline_prompt(messages));

  ASSERT_NE(request, nullptr);
  EXPECT_EQ(request->state().prompt, "<image>describe it");
  EXPECT_EQ(processor_->last_multimodal_type(),
            static_cast<uint32_t>(MMType::IMAGE));
}

TEST(OfflinePromptTest, RequiresOneMessageAndPreservesPlainText) {
  const std::vector<Message> messages{Message("user", "  final prompt\n")};
  const auto prompt = LLMRequestFactory::extract_offline_prompt(messages);
  EXPECT_EQ(prompt.text(), "  final prompt\n");
  EXPECT_THROW(LLMRequestFactory::extract_offline_prompt({}),
               std::invalid_argument);
  const std::vector<Message> turns{Message("user", "question"),
                                   Message("assistant", "answer")};
  EXPECT_THROW(LLMRequestFactory::extract_offline_prompt(turns),
               std::invalid_argument);
}

TEST_F(LLMRequestFactoryTest, MessageOverloadFailsWhenTemplateRejects) {
  auto factory = make_factory();
  chat_template_->set_succeed(false);
  CallbackCapture capture;
  RequestParams sp;
  // MMInputTransfer requires MMContentVec content; a text part is enough.
  MMContentVec content;
  content.emplace_back("text", std::string("hi"));
  std::vector<Message> messages;
  messages.emplace_back("user", content);

  auto request =
      factory->create(messages, sp, MMInput{}, make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(),
            "Failed to construct prompt from messages");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       CompletionPreservesAdmissionTimeBeforePromptProcessing) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  const std::chrono::steady_clock::time_point arrival_time{};
  auto request = factory->create(/*prompt=*/"describe this",
                                 /*mm_data=*/MMData{},
                                 sp,
                                 make_capture_callback(&capture),
                                 arrival_time);

  ASSERT_NE(request, nullptr);
  const std::optional<double> elapsed =
      request->server_elapsed_seconds(arrival_time + std::chrono::seconds(7));
  ASSERT_TRUE(elapsed.has_value());
  EXPECT_DOUBLE_EQ(*elapsed, 7.0);
}

TEST_F(LLMRequestFactoryTest,
       ChatPreservesAdmissionTimeBeforeMultimodalPreprocessing) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.request_id = "req-chat";
  sp.max_tokens = 16;
  // MMInputTransfer requires MMContentVec content; a text part is enough.
  MMContentVec content;
  content.emplace_back("text", std::string("hi"));
  std::vector<Message> messages;
  messages.emplace_back("user", content);

  const std::chrono::steady_clock::time_point arrival_time{};
  auto request = factory->create(messages,
                                 sp,
                                 MMInput{},
                                 make_capture_callback(&capture),
                                 /*offline_prompt=*/std::nullopt,
                                 arrival_time);

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
  const std::optional<double> elapsed =
      request->server_elapsed_seconds(arrival_time + std::chrono::seconds(7));
  ASSERT_TRUE(elapsed.has_value());
  EXPECT_DOUBLE_EQ(*elapsed, 7.0);
}

TEST_F(LLMRequestFactoryTest, RoutedTextChatPreservesTokensAndRequestTrace) {
  auto factory = make_factory();
  CallbackCapture capture;
  proto::ChatRequest chat;
  chat.set_service_request_id("gateway-attempt");
  chat.set_source_xservice_addr("gateway");
  chat.set_x_request_id("trace-id");
  chat.set_x_request_time("12345");
  chat.set_max_tokens(12);
  chat.mutable_routing()->set_decode_name("decode");
  chat.add_token_ids(8);
  chat.add_token_ids(42);
  RequestParams params(chat, /*x_rid=*/"", /*x_rtime=*/"");
  params.decode_address = chat.routing().decode_name();
  auto request = factory->create(
      std::vector<Message>{Message("user", "hello")},
      std::vector<int32_t>(chat.token_ids().begin(), chat.token_ids().end()),
      params,
      MMInput{},
      std::nullopt,
      make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_EQ(request->x_request_id(), "trace-id");
  EXPECT_EQ(request->x_request_time(), "12345");
  EXPECT_EQ(request->state().decode_address, "decode");
  EXPECT_EQ(request->state().prompt_tokens, (std::vector<int32_t>{8, 42}));
  request.reset();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, SuppliedTokensDoNotRequirePromptText) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams params;
  auto request = factory->create("",
                                 std::vector<int32_t>{7, 8, 9},
                                 MMData{},
                                 params,
                                 std::nullopt,
                                 make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  EXPECT_EQ(request->state().prompt_tokens, (std::vector<int32_t>{7, 8, 9}));
  EXPECT_FALSE(capture.called);
  request.reset();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RejectsSuppliedTokensOutsideVocabulary) {
  auto factory = make_factory();
  RequestParams params;
  params.service_request_id = "routed-request";
  params.source_xservice_addr = "source-service";
  RequestOutput failure;
  auto request = factory->create("",
                                 std::vector<int32_t>{1000},
                                 MMData{},
                                 params,
                                 std::nullopt,
                                 [&failure](const RequestOutput& output) {
                                   failure = output;
                                   return false;
                                 });
  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(failure.status.has_value());
  EXPECT_EQ(failure.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(failure.service_request_id, params.service_request_id);
  EXPECT_EQ(failure.target_xservice_addr, params.source_xservice_addr);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RequestObservesClientDisconnection) {
  auto factory = make_factory();
  brpc::Controller controller;
  DisconnectableCall call(&controller);
  CallbackCapture capture;
  auto request = factory->create("",
                                 std::vector<int32_t>{7},
                                 MMData{},
                                 RequestParams{},
                                 &call,
                                 make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  request->update_connection_status();
  EXPECT_FALSE(request->cancelled());
  call.disconnect();
  request->update_connection_status();
  EXPECT_TRUE(request->cancelled());
}

TEST_F(LLMRequestFactoryTest, TokenCountAndGenerationUseSamePreparedPrompt) {
  auto factory = make_factory();
  RequestParams params;
  params.add_special_tokens = false;
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("hello"));
  int32_t count = 0;
  ASSERT_TRUE(
      factory->count_chat_tokens(messages, params, MMInput{}, count).ok());
  EXPECT_FALSE(processor_->last_add_special_tokens());
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
  CallbackCapture capture;
  auto request = factory->create(
      std::move(messages), params, MMInput{}, make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  EXPECT_EQ(count, request->state().prompt_tokens.size());
  EXPECT_EQ(count, 3);
}

TEST_F(LLMRequestFactoryTest, TokenCountIncludesMultimodalProcessorExpansion) {
  auto factory = make_factory();
  processor_->set_processed_data(
      MMData(MMType::IMAGE, MMItemVec{MMDataItem(MMType::IMAGE)}));
  processor_->set_prompt_tokens({1, 2, 3, 4, 5, 6});
  MMInputItem image;
  image.type = MMType::IMAGE;
  image.decode_image = torch::ones({3, 2, 2});
  int32_t count = 0;
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("image question"));
  ASSERT_TRUE(
      factory
          ->count_chat_tokens(
              std::move(messages), RequestParams{}, MMInput({image}), count)
          .ok());
  EXPECT_EQ(count, 6);
  EXPECT_EQ(processor_->last_multimodal_type(),
            static_cast<uint32_t>(MMType::IMAGE));
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, CountingDoesNotApplyGenerationContextLimit) {
  auto factory = make_factory(/*vocab_size=*/1000, /*max_position=*/8);
  processor_->set_prompt_tokens(std::vector<int32_t>(12, 1));
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("long prompt"));
  int32_t count = 0;
  ASSERT_TRUE(factory
                  ->count_chat_tokens(
                      std::move(messages), RequestParams{}, MMInput{}, count)
                  .ok());
  EXPECT_EQ(count, 12);
  CallbackCapture capture;
  EXPECT_EQ(factory->create("long prompt",
                            MMData{},
                            RequestParams{},
                            make_capture_callback(&capture)),
            nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->message(), "Prompt is too long");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, CountingFailureDoesNotReleaseGenerationSlot) {
  auto factory = make_factory();
  processor_->set_process_prompt_succeed(false);
  int32_t count = 0;
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("hello"));
  const Status status = factory->count_chat_tokens(
      std::move(messages), RequestParams{}, MMInput{}, count);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, SpeculativeTokensReserveModelContext) {
  auto factory = make_factory(/*vocab_size=*/1000, /*max_position=*/8);
  options_.num_speculative_tokens(4);
  RequestParams params;
  params.min_tokens = 2;
  CallbackCapture capture;
  EXPECT_EQ(factory->create(
                "hello", MMData{}, params, make_capture_callback(&capture)),
            nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       RoutedRequestKeepsResponseMetadataAndBatchCallback) {
  auto initial_factory = make_factory();
  initial_factory.reset();
  options_.enable_service_routing(true);
  size_t forwarded = 0;
  LLMRequestFactory factory(
      processor_.get(),
      chat_template_.get(),
      tokenizer_.get(),
      &model_args_,
      &options_,
      &rate_limiter_,
      [&forwarded](const std::vector<RequestOutput>& outputs) {
        forwarded += outputs.size();
        return std::vector<bool>(outputs.size(), true);
      });
  RequestParams params;
  params.source_xservice_addr = "source-service";
  params.service_request_id = "service-request";
  params.response_model = "response-model";
  params.decode_address = "decode-address";
  params.ttft_slo_ms = 123;
  CallbackCapture capture;
  auto request = factory.create(
      "hello", MMData{}, params, make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  EXPECT_EQ(request->state().response_model, params.response_model);
  EXPECT_EQ(request->state().decode_address, params.decode_address);
  EXPECT_EQ(request->state().scheduler_param.ttft_slo_ms, params.ttft_slo_ms);
  ASSERT_TRUE(request->state().outputs_func);
  EXPECT_EQ(request->state().outputs_func({RequestOutput{}}),
            (std::vector<bool>{true}));
  EXPECT_EQ(forwarded, 1);
}

class LLMChatTemplateTest
    : public ::testing::TestWithParam<std::tuple<std::string, bool>> {};

TEST_P(LLMChatTemplateTest, GenerationAndCountingUseSelectedTemplate) {
  const auto& [model_type, thinking] = GetParam();

  TokenizerArgs tokenizer_args;
  tokenizer_args.bos_token("<｜begin▁of▁sentence｜>")
      .chat_template(
          "jinja:{{ messages[0].content }}"
          "{% if thinking %}<think>{% else %}</think>{% endif %}");
  auto chat_template = ChatTemplateFactory::create(tokenizer_args, model_type);
  auto tokenizer = std::make_shared<FakeTokenizer>(/*vocab_size=*/1000);
  ModelArgs model_args;
  model_args.model_type(model_type)
      .vocab_size(1000)
      .max_position_embeddings(2048)
      .eos_token_id(-1);
  MultimodalProcessor<TextPromptProcessor> processor(
      model_args, tokenizer, tokenizer_args);
  Options options;
  RateLimiter rate_limiter(/*max_concurrent_requests=*/0);
  ASSERT_TRUE(rate_limiter.acquire().ok());
  LLMRequestFactory factory(&processor,
                            chat_template.get(),
                            tokenizer.get(),
                            &model_args,
                            &options,
                            &rate_limiter);
  RequestParams params;
  params.max_tokens = 16;
  params.chat_template_kwargs = {{"thinking", thinking},
                                 {"reasoning_effort", "low"}};
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("hello"));

  std::string expected;
  if (model_type == "qwen3") {
    expected = "jinja:hello";
  } else {
    expected = "<｜begin▁of▁sentence｜>";
    if (model_type == "deepseek_v41" && thinking) {
      expected +=
          "<｜System｜>Reasoning Effort: 50 (range 1-100, the higher "
          "the value, the more thorough the reasoning)\n\n";
    }
    expected += "<｜User｜>hello<｜Assistant｜>";
  }
  expected += thinking ? "<think>" : "</think>";
  std::vector<int32_t> expected_tokens;
  ASSERT_TRUE(tokenizer->encode(expected, &expected_tokens));

  int32_t count = 0;
  ASSERT_TRUE(
      factory.count_chat_tokens(messages, params, MMInput{}, count).ok());
  EXPECT_EQ(count, expected_tokens.size());
  CallbackCapture capture;
  auto request = factory.create(
      std::move(messages), params, MMInput{}, make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_EQ(request->state().prompt, expected);
  EXPECT_EQ(request->state().prompt_tokens, expected_tokens);
}

INSTANTIATE_TEST_SUITE_P(ModelTemplates,
                         LLMChatTemplateTest,
                         ::testing::Combine(::testing::Values("deepseek_v32",
                                                              "deepseek_v4",
                                                              "deepseek_v41",
                                                              "qwen3"),
                                            ::testing::Bool()));

class BatchTextTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const override {
    attempted_texts_.emplace_back(text);
    if (!fallback_.encode(text, ids, add_special_tokens)) {
      return false;
    }
    if (add_special_tokens) {
      ids->insert(ids->begin(), 990);
      ids->emplace_back(991);
    }
    return true;
  }
  bool encode_prompt(const PromptText& prompt,
                     std::vector<int32_t>* ids,
                     bool add_special_tokens) const override {
    validated_prompt_ = prompt.has_validated_utf8();
    return encode(prompt.text(), ids, add_special_tokens);
  }
  bool validated_prompt() const { return validated_prompt_; }

  bool batch_encode(const std::vector<std::string>& texts,
                    std::vector<std::vector<int32_t>>* ids,
                    bool add_special_tokens = true) const override {
    batch_texts_.emplace_back(texts);
    batch_special_.emplace_back(add_special_tokens);
    return Tokenizer::batch_encode(texts, ids, add_special_tokens);
  }
  size_t vocab_size() const override { return 1000; }
  std::optional<int32_t> token_to_id(
      const std::string_view& text) const override {
    return text == "<pad>" ? std::optional<int32_t>(0) : std::nullopt;
  }
  std::string decode_token(int32_t id) const override {
    return id > 0 && id < 256 ? std::string(1, static_cast<char>(id)) : "";
  }
  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<BatchTextTokenizer>(*this);
  }
  void clear_calls() {
    attempted_texts_.clear();
    batch_texts_.clear();
    batch_special_.clear();
  }
  const auto& attempted_texts() const { return attempted_texts_; }
  const auto& batch_texts() const { return batch_texts_; }
  const auto& batch_special() const { return batch_special_; }

 private:
  FakeTokenizer fallback_{1000};
  mutable bool validated_prompt_ = false;
  mutable std::vector<std::string> attempted_texts_;
  mutable std::vector<std::vector<std::string>> batch_texts_;
  mutable std::vector<bool> batch_special_;
};

class LLMTextBatchTest : public ::testing::Test {
 protected:
  std::unique_ptr<LLMRequestFactory> make_factory(int32_t max_context = 2048,
                                                  int32_t pad_length = 0) {
    model_args_.vocab_size(1000)
        .max_position_embeddings(max_context)
        .eos_token_id(-1);
    TokenizerArgs args;
    args.pad_token("<pad>").chat_template(
        "{{ messages[0].content }}"
        "{% if thinking %}<think>\n{% else %}</think>\n{% endif %}");
    tokenizer_ = std::make_shared<BatchTextTokenizer>();
    processor_ = std::make_unique<CacheableMultimodalProcessor>(
        std::make_unique<MultimodalProcessor<TextPromptProcessor>>(
            model_args_, tokenizer_, args, pad_length),
        8);
    chat_template_ = std::make_unique<RustChatTemplate>(args);
    return std::make_unique<LLMRequestFactory>(processor_.get(),
                                               chat_template_.get(),
                                               tokenizer_.get(),
                                               &model_args_,
                                               &options_,
                                               &rate_limiter_);
  }
  void acquire_slots(size_t count) {
    for (size_t i = 0; i < count; ++i) {
      ASSERT_TRUE(rate_limiter_.acquire().ok());
    }
  }
  BatchOutputCallback capture(size_t size) {
    outputs_.resize(size);
    calls_.assign(size, 0);
    return [this](size_t i, RequestOutput output) {
      ++calls_.at(i);
      outputs_.at(i) = std::move(output);
      return false;
    };
  }
  std::shared_ptr<BatchTextTokenizer> tokenizer_;
  std::unique_ptr<MultimodalProcessorBase> processor_;
  std::unique_ptr<ChatTemplate> chat_template_;
  ModelArgs model_args_;
  Options options_;
  RateLimiter rate_limiter_{/*max_concurrent_requests=*/0};
  std::vector<std::optional<RequestOutput>> outputs_;
  std::vector<int32_t> calls_;
};

TEST_F(LLMTextBatchTest, RenderedTextKeepsUtf8ValidationAndPadding) {
  auto factory = make_factory(/*max_context=*/128, /*pad_length=*/32);
  acquire_slots(1);
  CallbackCapture capture;
  const ChatMessages messages{Message("user", "hello")};
  RequestParams params;
  params.add_special_tokens = false;
  auto request = factory->create(
      messages, params, MMInput{}, make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_TRUE(tokenizer_->validated_prompt());
  EXPECT_EQ(tokenizer_->attempted_texts(),
            (std::vector<std::string>{request->state().prompt}));
  ASSERT_EQ(request->state().prompt_tokens.size(), 32u);
  EXPECT_EQ(request->state().prompt_tokens.front(), 0);
  int32_t count = 0;
  ASSERT_TRUE(
      factory->count_chat_tokens(messages, params, MMInput{}, count).ok());
  EXPECT_EQ(count, 32);
}

TEST_F(LLMTextBatchTest, RejectsImageUrlBeforeTryingToReadIt) {
  auto factory = make_factory();
  ChatMessages messages;
  messages.emplace_back(
      "user",
      MMContentVec{
          MMContent("image_url", ImageURL{.url = "invalid://unreadable"})});
  int32_t count = 0;
  const auto status = factory->count_chat_tokens(
      std::move(messages), RequestParams{}, MMInput{}, count);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(), "Media input requires a multimodal model.");
  EXPECT_TRUE(tokenizer_->attempted_texts().empty());
}

TEST_F(LLMTextBatchTest, GenerationAndCountingReportTheSamePromptError) {
  auto factory = make_factory();
  acquire_slots(/*count=*/1);
  CallbackCapture capture;
  auto request = factory->create(
      "FAIL", MMData{}, RequestParams{}, make_capture_callback(&capture));
  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Failed to process prompt.");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);

  int32_t count = 0;
  const auto status = factory->count_chat_tokens(
      {Message("user", "FAIL")}, RequestParams{}, MMInput{}, count);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(), "Failed to process prompt.");
}

TEST_F(LLMTextBatchTest, MixedBatchReleasesOnlyFailedRequestSlots) {
  auto factory = make_factory();
  acquire_slots(/*count=*/3);
  auto requests =
      factory->create_batch(std::vector<std::string>{"", "ok", "FAIL"},
                            std::vector<MMData>(3),
                            {RequestParams{}},
                            capture(/*size=*/3));
  ASSERT_EQ(requests.size(), 3u);
  EXPECT_NE(requests[1], nullptr);
  EXPECT_EQ(calls_, (std::vector<int32_t>{1, 0, 1}));
  for (const size_t i : {0U, 2U}) {
    EXPECT_EQ(requests[i], nullptr);
    ASSERT_TRUE(outputs_[i].has_value());
    ASSERT_TRUE(outputs_[i]->status.has_value());
    EXPECT_EQ(outputs_[i]->status->code(), StatusCode::INVALID_ARGUMENT);
  }
  EXPECT_EQ(outputs_[0]->status->message(), "Prompt is empty");
  EXPECT_EQ(outputs_[2]->status->message(), "Failed to process prompt.");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
  requests.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMTextBatchTest, RejectsOnlyMediaRowsOnATextOnlyModel) {
  auto factory = make_factory();
  acquire_slots(/*count=*/3);
  std::vector<MMData> data(3);
  data[1] = MMData(MMType::IMAGE, MMItemVec{MMDataItem(MMType::IMAGE)});
  auto requests =
      factory->create_batch(std::vector<std::string>{"left", "image", "right"},
                            std::move(data),
                            {RequestParams{}},
                            capture(/*size=*/3));

  ASSERT_EQ(requests.size(), 3u);
  EXPECT_NE(requests[0], nullptr);
  EXPECT_EQ(requests[1], nullptr);
  EXPECT_NE(requests[2], nullptr);
  EXPECT_EQ(calls_, (std::vector<int32_t>{0, 1, 0}));
  ASSERT_TRUE(outputs_[1].has_value());
  EXPECT_EQ(outputs_[1]->status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 2);
  requests.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMTextBatchTest, RejectsMediaWhenCountingChatTokens) {
  auto factory = make_factory();
  MMInputItem image;
  image.type = MMType::IMAGE;
  image.decode_image = torch::ones({3, 2, 2});
  int32_t count = 0;
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("image question"));
  const Status status = factory->count_chat_tokens(
      std::move(messages), RequestParams{}, MMInput({image}), count);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(), "Media input requires a multimodal model.");
}

TEST_F(LLMTextBatchTest, JsonReasoningUsesInstanceDefaultsAndRequestOverrides) {
  struct TestCase {
    const char* name;
    std::optional<std::string> reasoning_parser;
    nlohmann::json kwargs;
    std::optional<ChatTemplateGenerationMode> generation_mode;
    bool expected_reasoning;
  };
  const std::vector<TestCase> test_cases = {
      {"unset_parser",
       std::nullopt,
       nlohmann::json::object(),
       std::nullopt,
       false},
      {"empty_parser", "", nlohmann::json::object(), std::nullopt, false},
      {"named_parser", "qwen3", nlohmann::json::object(), std::nullopt, true},
      {"enable_thinking_false",
       "qwen3",
       {{"enable_thinking", false}},
       std::nullopt,
       false},
      {"enable_thinking_true",
       "",
       {{"enable_thinking", true}},
       std::nullopt,
       true},
      {"thinking_false", "qwen3", {{"thinking", false}}, std::nullopt, false},
      {"thinking_true", std::nullopt, {{"thinking", true}}, std::nullopt, true},
      {"thinking_overrides_false_key",
       "qwen3",
       {{"enable_thinking", false}, {"thinking", true}},
       std::nullopt,
       true},
      {"enable_thinking_overrides_false_key",
       "qwen3",
       {{"enable_thinking", true}, {"thinking", false}},
       std::nullopt,
       true},
      {"non_boolean_keys",
       "qwen3",
       {{"enable_thinking", "true"}, {"thinking", 1}},
       std::nullopt,
       false},
      {"unrelated_kwargs",
       "qwen3",
       {{"reasoning_effort", "low"}},
       std::nullopt,
       true},
      {"chat_mode_overrides_defaults_and_kwargs",
       "qwen3",
       {{"enable_thinking", true}, {"thinking", true}},
       ChatTemplateGenerationMode::CHAT,
       false},
      {"reasoning_mode_overrides_defaults_and_kwargs",
       "",
       {{"enable_thinking", false}, {"thinking", false}},
       ChatTemplateGenerationMode::REASONING,
       true},
  };
  ModelConfig& config = ModelConfig::get_instance();
  const std::string previous_parser = config.reasoning_parser();
  ScopeGuard restore([&] { config.reasoning_parser(previous_parser); });
  auto factory = make_factory();

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    options_.reasoning_parser(test_case.reasoning_parser);
    config.reasoning_parser(test_case.reasoning_parser &&
                                    !test_case.reasoning_parser->empty()
                                ? ""
                                : "qwen3");
    RequestParams params;
    params.response_format = ResponseFormatType::JSON_OBJECT;
    params.chat_template_kwargs = test_case.kwargs;
    CallbackCapture capture;
    ASSERT_TRUE(rate_limiter_.acquire().ok());

    auto request = factory->create("describe this",
                                   /*prompt_tokens=*/std::nullopt,
                                   MMData{},
                                   params,
                                   /*call=*/std::nullopt,
                                   make_capture_callback(&capture),
                                   test_case.generation_mode);

    ASSERT_NE(request, nullptr);
    EXPECT_FALSE(capture.called);
    EXPECT_TRUE(request->state().sampling_param.json_object);
    EXPECT_EQ(request->state().json_reasoning_enabled,
              test_case.expected_reasoning);
    ASSERT_EQ(request->sequences().size(), 1U);
    const JsonObjectGrammarState* grammar_state =
        request->sequences().front()->json_object_state();
    ASSERT_NE(grammar_state, nullptr);
    EXPECT_EQ(grammar_state->snapshot().reasoning_enabled,
              test_case.expected_reasoning);
    if (test_case.expected_reasoning) {
      JsonObjectGrammarState after_reasoning = grammar_state->clone_state();
      std::vector<int32_t> end_tokens;
      ASSERT_TRUE(tokenizer_->encode("</think>",
                                     &end_tokens,
                                     /*add_special_tokens=*/false));
      for (const int32_t token : end_tokens) {
        ASSERT_TRUE(after_reasoning.accept_token(token));
      }
      EXPECT_FALSE(after_reasoning.in_reasoning());
    }
    request.reset();
    EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
  }
}

TEST_F(LLMTextBatchTest, BatchMatchesSingleTokensPaddingSamplingAndStops) {
  auto factory = make_factory(/*max_context=*/2048, /*pad_length=*/8);
  const std::vector<std::string> prompts = {"a", "bb", "ccc", "dddd"};
  std::vector<RequestParams> params(prompts.size());
  std::vector<std::shared_ptr<Request>> references;
  references.reserve(prompts.size());
  acquire_slots(prompts.size() * 2);
  for (size_t i = 0; i < prompts.size(); ++i) {
    params[i].add_special_tokens = i % 2 == 0;
    params[i].temperature = 0.3 + static_cast<double>(i) * 0.1;
    params[i].max_tokens = 11;
    params[i].ignore_eos = true;
    params[i].stop = {"x"};
    references.emplace_back(factory->create(
        prompts[i], MMData{}, params[i], [](const RequestOutput&) {
          ADD_FAILURE() << "Single reference unexpectedly failed";
          return false;
        }));
    ASSERT_NE(references.back(), nullptr);
  }
  tokenizer_->clear_calls();
  auto requests = factory->create_batch(prompts,
                                        std::vector<MMData>(prompts.size()),
                                        params,
                                        capture(prompts.size()));
  ASSERT_EQ(requests.size(), prompts.size());
  for (size_t i = 0; i < prompts.size(); ++i) {
    ASSERT_NE(requests[i], nullptr);
    EXPECT_EQ(requests[i]->state().prompt, prompts[i]);
    EXPECT_EQ(requests[i]->state().prompt_tokens,
              references[i]->state().prompt_tokens);
    EXPECT_EQ(requests[i]->state().prompt_tokens.size(), 8);
    EXPECT_EQ(requests[i]->state().sampling_param.temperature,
              references[i]->state().sampling_param.temperature);
    EXPECT_EQ(requests[i]->state().stopping_checker.get_stop_sequences(),
              references[i]->state().stopping_checker.get_stop_sequences());
    EXPECT_EQ(requests[i]->state().stopping_checker.get_max_generated_tokens(),
              11);
    EXPECT_TRUE(requests[i]->state().stopping_checker.get_ignore_eos());
    EXPECT_EQ(calls_[i], 0);
  }
  EXPECT_EQ(
      tokenizer_->batch_texts(),
      (std::vector<std::vector<std::string>>{{"bb", "dddd"}, {"a", "ccc"}}));
  EXPECT_EQ(tokenizer_->batch_special(), (std::vector<bool>{false, true}));
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 8);
  requests.clear();
  references.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMTextBatchTest,
       FailuresKeepIndicesErrorPriorityAndRateLimitOwnership) {
  auto factory = make_factory(/*max_context=*/8);
  const std::vector<std::string> prompts = {
      "", "", "ok", "FAIL-one", "later", "FAIL-two", "tail", "12345678", "end"};
  std::vector<RequestParams> params(prompts.size());
  for (size_t i = 0; i < params.size(); ++i) {
    params[i].add_special_tokens = false;
    params[i].service_request_id = "request-" + std::to_string(i);
    params[i].source_xservice_addr = "peer:1";
  }
  params[0].temperature = -1;
  acquire_slots(prompts.size());
  auto requests = factory->create_batch(prompts,
                                        std::vector<MMData>(prompts.size()),
                                        params,
                                        capture(prompts.size()));
  for (const size_t i : {0U, 1U, 3U, 5U, 7U}) {
    EXPECT_EQ(requests[i], nullptr);
    EXPECT_EQ(calls_[i], 1);
    ASSERT_TRUE(outputs_[i].has_value());
    EXPECT_EQ(outputs_[i]->status->code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(outputs_[i]->service_request_id, params[i].service_request_id);
    EXPECT_EQ(outputs_[i]->target_xservice_addr, "peer:1");
  }
  EXPECT_EQ(outputs_[0]->status->message(),
            "temperature must be finite and non-negative");
  EXPECT_EQ(outputs_[1]->status->message(), "Prompt is empty");
  EXPECT_EQ(outputs_[3]->status->message(), "Failed to process prompt.");
  EXPECT_EQ(outputs_[5]->status->message(), "Failed to process prompt.");
  EXPECT_EQ(outputs_[7]->status->message(), "Prompt is too long");
  for (const size_t i : {2U, 4U, 6U, 8U}) {
    ASSERT_NE(requests[i], nullptr);
    EXPECT_EQ(requests[i]->state().prompt, prompts[i]);
    EXPECT_EQ(calls_[i], 0);
  }
  EXPECT_EQ(
      tokenizer_->attempted_texts(),
      (std::vector<std::string>{
          "ok", "FAIL-one", "later", "FAIL-two", "tail", "12345678", "end"}));
  EXPECT_EQ(tokenizer_->batch_texts().size(), 3);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 4);
  requests.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMTextBatchTest, ChatBatchPreservesGenerationModeAndJsonConstraints) {
  auto factory = make_factory();
  const std::vector<std::vector<Message>> conversations = {
      {Message("user", std::string("left"))},
      {Message("user", std::string("right"))}};
  std::vector<RequestParams> params(2);
  for (size_t i = 0; i < params.size(); ++i) {
    params[i].response_format = ResponseFormatType::JSON_OBJECT;
    params[i].chat_template_kwargs = {{"thinking", i == 0}};
  }
  acquire_slots(4);
  std::vector<std::shared_ptr<Request>> references;
  references.reserve(2);
  for (size_t i = 0; i < conversations.size(); ++i) {
    references.emplace_back(factory->create(
        conversations[i], params[i], MMInput{}, [](const RequestOutput&) {
          ADD_FAILURE();
          return false;
        }));
    ASSERT_NE(references.back(), nullptr);
  }
  tokenizer_->clear_calls();
  auto requests = factory->create_batch(conversations, params, capture(2));
  for (size_t i = 0; i < requests.size(); ++i) {
    ASSERT_NE(requests[i], nullptr);
    EXPECT_EQ(requests[i]->state().prompt, references[i]->state().prompt);
    EXPECT_EQ(requests[i]->state().prompt_tokens,
              references[i]->state().prompt_tokens);
    EXPECT_EQ(requests[i]->state().json_reasoning_enabled,
              references[i]->state().json_reasoning_enabled);
    EXPECT_EQ(requests[i]->state().json_reasoning_enabled, i == 0);
    EXPECT_NE(requests[i]->state().json_object_grammar, nullptr);
    EXPECT_EQ(calls_[i], 0);
  }
  EXPECT_EQ(tokenizer_->batch_texts().size(), 1);
  requests.clear();
  references.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMTextBatchTest, StopEncodingFailureRejectsOnlyItsRequest) {
  auto factory = make_factory();
  acquire_slots(2);
  std::vector<RequestParams> params(2);
  params[0].stop = {"FAIL-stop"};
  auto requests = factory->create_batch(std::vector<std::string>{"one", "two"},
                                        std::vector<MMData>(2),
                                        params,
                                        capture(2));
  EXPECT_EQ(requests[0], nullptr);
  EXPECT_EQ(calls_[0], 1);
  ASSERT_TRUE(outputs_[0].has_value());
  EXPECT_EQ(outputs_[0]->status->code(), StatusCode::INVALID_ARGUMENT);
  ASSERT_NE(requests[1], nullptr);
  EXPECT_EQ(calls_[1], 0);
  EXPECT_EQ(tokenizer_->batch_texts().size(), 1);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
  requests.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMTextBatchTest, EmptyBatchesDoNotConsumeSlotsOrEncode) {
  auto factory = make_factory();
  auto cb = capture(0);
  EXPECT_TRUE(
      factory->create_batch(std::vector<std::string>{}, {}, {}, cb).empty());
  EXPECT_TRUE(factory
                  ->create_batch(std::vector<std::vector<Message>>{},
                                 {RequestParams{}},
                                 cb)
                  .empty());
  EXPECT_TRUE(tokenizer_->attempted_texts().empty());
  EXPECT_TRUE(tokenizer_->batch_texts().empty());
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       BatchPreservesMultimodalPayloadWithoutBatchingIt) {
  auto factory = make_factory();
  ASSERT_TRUE(rate_limiter_.acquire().ok());
  ASSERT_TRUE(rate_limiter_.acquire().ok());
  std::vector<MMData> data(3);
  data[1] = MMData(MMType::IMAGE, MMItemVec{MMDataItem(MMType::IMAGE)});
  std::vector<int32_t> calls(3, 0);
  auto requests =
      factory->create_batch(std::vector<std::string>{"left", "image", "right"},
                            std::move(data),
                            {RequestParams{}},
                            [&calls](size_t i, RequestOutput) {
                              ++calls[i];
                              return false;
                            });
  ASSERT_EQ(requests.size(), 3);
  for (const auto& request : requests) {
    ASSERT_NE(request, nullptr);
  }
  EXPECT_TRUE(requests[0]->state().mm_data.empty());
  EXPECT_TRUE(requests[1]->state().mm_data.has(MMType::IMAGE));
  EXPECT_TRUE(requests[2]->state().mm_data.empty());
  EXPECT_EQ(calls, (std::vector<int32_t>{0, 0, 0}));
  requests.clear();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, BatchReportsEachChatRenderingFailureOnce) {
  auto factory = make_factory();
  chat_template_->set_succeed(false);
  ASSERT_TRUE(rate_limiter_.acquire().ok());
  std::vector<int32_t> calls(2, 0);
  auto requests = factory->create_batch(
      std::vector<std::vector<Message>>{
          {Message("user", std::string("left"))},
          {Message("user", std::string("right"))}},
      {RequestParams{}},
      [&calls](size_t i, RequestOutput output) {
        ++calls[i];
        EXPECT_EQ(output.status->message(),
                  "Failed to construct prompt from messages");
        return false;
      });
  EXPECT_EQ(requests, (std::vector<std::shared_ptr<Request>>(2)));
  EXPECT_EQ(calls, (std::vector<int32_t>{1, 1}));
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, BatchRejectsEmptyProcessedTokens) {
  auto factory = make_factory();
  processor_->set_prompt_tokens({});
  ASSERT_TRUE(rate_limiter_.acquire().ok());
  std::vector<int32_t> calls(2, 0);
  auto requests = factory->create_batch(
      std::vector<std::string>{"left", "right"},
      std::vector<MMData>(2),
      {RequestParams{}},
      [&calls](size_t i, RequestOutput output) {
        ++calls[i];
        EXPECT_EQ(output.status->message(), "Prompt tokens are empty.");
        return false;
      });
  EXPECT_EQ(requests, (std::vector<std::shared_ptr<Request>>(2)));
  EXPECT_EQ(calls, (std::vector<int32_t>{1, 1}));
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

}  // namespace
}  // namespace xllm
