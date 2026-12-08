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

// Testing steps:
// 1. start the xllm server first
// 2. run the test with disabled cases enabled
// XLLM_TEST_BASE_URL=http://127.0.0.1:9977 XLLM_TEST_MODEL=Qwen3-8B
//     ./build/lib.linux-aarch64-cpython-311/xllm/openai_service_test
//     --gtest_also_run_disabled_tests

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>

namespace xllm {
namespace {

struct TestConfig {
  std::string base_url;
  std::string model;
  std::string api_key;

  static TestConfig get() {
    TestConfig config;
    const char* url_env = std::getenv("XLLM_TEST_BASE_URL");
    config.base_url = url_env ? url_env : "http://127.0.0.1:9977";

    const char* model_env = std::getenv("XLLM_TEST_MODEL");
    config.model = model_env ? model_env : "my_model";

    const char* key_env = std::getenv("XLLM_TEST_API_KEY");
    config.api_key = key_env ? key_env : "xllm-test-123456";
    return config;
  }
};

struct HttpResult {
  bool controller_failed = false;
  int status_code = 0;
  std::string content_type;
  std::string error_text;
  std::string body;
  nlohmann::json json = nullptr;
};

class HttpClient {
 public:
  explicit HttpClient(const std::string& base_url) {
    brpc::ChannelOptions options;
    options.protocol = brpc::PROTOCOL_HTTP;
    options.connection_type = brpc::CONNECTION_TYPE_POOLED;
    options.timeout_ms = 60000;
    options.max_retry = 3;

    if (channel_.Init(base_url.c_str(), &options) != 0) {
      LOG(ERROR) << "Failed to init channel for " << base_url;
    }
  }

  HttpResult post(const std::string& path,
                  const nlohmann::json& body,
                  const std::map<std::string, std::string>& headers) {
    brpc::Controller cntl;
    cntl.http_request().uri() = path;
    cntl.http_request().set_method(brpc::HTTP_METHOD_POST);
    cntl.http_request().set_content_type("application/json");
    for (const auto& [key, value] : headers) {
      cntl.http_request().SetHeader(key, value);
    }
    cntl.request_attachment().append(body.dump());

    channel_.CallMethod(nullptr, &cntl, nullptr, nullptr, nullptr);

    HttpResult result;
    result.controller_failed = cntl.Failed();
    result.status_code = cntl.http_response().status_code();
    result.content_type = cntl.http_response().content_type();
    result.error_text = cntl.ErrorText();
    result.body = cntl.response_attachment().to_string();
    if (!result.body.empty()) {
      try {
        result.json = nlohmann::json::parse(result.body);
      } catch (const std::exception&) {
        result.json = nullptr;
      }
    }
    return result;
  }

 private:
  brpc::Channel channel_;
};

std::string describe_result(const HttpResult& result) {
  std::string description = "status=" + std::to_string(result.status_code);
  if (!result.content_type.empty()) {
    description += ", content_type=" + result.content_type;
  }
  if (!result.error_text.empty()) {
    description += ", error=" + result.error_text;
  }
  if (!result.body.empty()) {
    description += ", body=" + result.body;
  }
  return description;
}

void expect_error_contains(const HttpResult& result,
                           const std::string& expected_fragment) {
  const std::string haystack =
      result.error_text + "\n" + result.body + "\n" + result.json.dump();
  EXPECT_NE(haystack.find(expected_fragment), std::string::npos)
      << "Expected fragment '" << expected_fragment
      << "' in response, got: " << describe_result(result);
}

void expect_logprobs_shape(const nlohmann::json& choice) {
  ASSERT_TRUE(choice.contains("logprobs"));
  ASSERT_TRUE(choice["logprobs"].is_object());
  ASSERT_TRUE(choice["logprobs"].contains("tokens"));
  ASSERT_TRUE(choice["logprobs"].contains("token_ids"));
  ASSERT_TRUE(choice["logprobs"].contains("token_logprobs"));
  ASSERT_TRUE(choice["logprobs"]["tokens"].is_array());
  ASSERT_TRUE(choice["logprobs"]["token_ids"].is_array());
  ASSERT_TRUE(choice["logprobs"]["token_logprobs"].is_array());
  EXPECT_EQ(choice["logprobs"]["tokens"].size(),
            choice["logprobs"]["token_ids"].size());
  EXPECT_EQ(choice["logprobs"]["tokens"].size(),
            choice["logprobs"]["token_logprobs"].size());
}

class DISABLED_OpenAIServerFeaturesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config_ = TestConfig::get();
    client_ = std::make_unique<HttpClient>(config_.base_url);
  }

  std::map<std::string, std::string> get_headers() const {
    return {{"Authorization", "Bearer " + config_.api_key},
            {"Content-Type", "application/json"}};
  }

  nlohmann::json make_sample_request(const std::string& prompt,
                                     int logprobs = 3) const {
    return {{"model", config_.model},
            {"prompt", prompt},
            {"selector", {{"type", "literal"}, {"value", "<emb_0>"}}},
            {"logprobs", logprobs},
            {"request_id", "sample-it"}};
  }

  void expect_sample_choice(const nlohmann::json& choice,
                            std::size_t expected_index,
                            std::size_t max_logprobs) const {
    EXPECT_EQ(choice["index"], expected_index);
    ASSERT_TRUE(choice.contains("finish_reason"));
    ASSERT_TRUE(choice.contains("text"));
    expect_logprobs_shape(choice);
    EXPECT_LE(choice["logprobs"]["tokens"].size(), max_logprobs);
    const std::string finish_reason = choice["finish_reason"];
    EXPECT_TRUE(finish_reason == "selector_match" ||
                finish_reason == "empty_logprobs")
        << "Unexpected finish_reason: " << finish_reason;
    if (!choice["logprobs"]["tokens"].empty()) {
      EXPECT_EQ(choice["text"], choice["logprobs"]["tokens"][0]);
    } else {
      EXPECT_TRUE(choice["text"].empty());
      EXPECT_EQ(finish_reason, "empty_logprobs");
    }
  }

  TestConfig config_;
  std::unique_ptr<HttpClient> client_;
};

TEST_F(DISABLED_OpenAIServerFeaturesTest, SampleSingleMatch) {
  const HttpResult result =
      client_->post("/v1/sample",
                    make_sample_request("Classify <emb_0> in one token."),
                    get_headers());

  ASSERT_FALSE(result.controller_failed) << describe_result(result);
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  EXPECT_EQ(result.content_type, "application/json") << describe_result(result);
  ASSERT_TRUE(result.json.is_object()) << describe_result(result);
  EXPECT_EQ(result.json["id"], "sample-it");
  EXPECT_EQ(result.json["object"], "sample_completion");
  EXPECT_EQ(result.json["model"], config_.model);
  ASSERT_TRUE(result.json.contains("choices"));
  ASSERT_EQ(result.json["choices"].size(), 1);
  expect_sample_choice(result.json["choices"][0], 0, 3);
}

TEST_F(DISABLED_OpenAIServerFeaturesTest, SampleMultipleMatchesStayOrdered) {
  const HttpResult result = client_->post(
      "/v1/sample", make_sample_request("A<emb_0>B<emb_0>C"), get_headers());

  ASSERT_FALSE(result.controller_failed) << describe_result(result);
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  ASSERT_TRUE(result.json.is_object()) << describe_result(result);
  ASSERT_TRUE(result.json.contains("choices"));
  ASSERT_EQ(result.json["choices"].size(), 2);
  expect_sample_choice(result.json["choices"][0], 0, 3);
  expect_sample_choice(result.json["choices"][1], 1, 3);
}

TEST_F(DISABLED_OpenAIServerFeaturesTest,
       SampleSelectorMissReturnsEmptyChoices) {
  const HttpResult result = client_->post(
      "/v1/sample", make_sample_request("plain text"), get_headers());

  ASSERT_FALSE(result.controller_failed) << describe_result(result);
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  ASSERT_TRUE(result.json.is_object()) << describe_result(result);
  EXPECT_EQ(result.json["id"], "sample-it");
  EXPECT_EQ(result.json["object"], "sample_completion");
  ASSERT_TRUE(result.json.contains("choices"));
  EXPECT_TRUE(result.json["choices"].empty());
}

TEST_F(DISABLED_OpenAIServerFeaturesTest,
       SampleRejectsUnsupportedSelectorType) {
  nlohmann::json request = make_sample_request("A<emb_0>");
  request["selector"]["type"] = "regex";
  const HttpResult result = client_->post("/v1/sample", request, get_headers());

  EXPECT_NE(result.status_code, 200) << describe_result(result);
  expect_error_contains(result, "literal");
}

TEST_F(DISABLED_OpenAIServerFeaturesTest, SampleRejectsOutOfRangeLogprobs) {
  nlohmann::json request = make_sample_request("A<emb_0>");
  request["logprobs"] = 0;
  const HttpResult result = client_->post("/v1/sample", request, get_headers());

  EXPECT_NE(result.status_code, 200) << describe_result(result);
  expect_error_contains(result, "between 1 and 5");
}

TEST_F(DISABLED_OpenAIServerFeaturesTest, CompletionsRegressionSmoke) {
  nlohmann::json request = {{"model", config_.model},
                            {"prompt", "Say hi."},
                            {"max_tokens", 1},
                            {"temperature", 0.0}};
  const HttpResult result =
      client_->post("/v1/completions", request, get_headers());

  ASSERT_FALSE(result.controller_failed) << describe_result(result);
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  EXPECT_EQ(result.content_type, "application/json") << describe_result(result);
  ASSERT_TRUE(result.json.is_object()) << describe_result(result);
  ASSERT_TRUE(result.json.contains("choices"));
  ASSERT_EQ(result.json["choices"].size(), 1);
  EXPECT_EQ(result.json["choices"][0]["index"], 0);
  ASSERT_TRUE(result.json.contains("usage"));
}

TEST_F(DISABLED_OpenAIServerFeaturesTest, ChatCompletionsRegressionSmoke) {
  nlohmann::json request = {
      {"model", config_.model},
      {"messages", {{{"role", "user"}, {"content", "Say hi."}}}},
      {"max_tokens", 1},
      {"temperature", 0.0}};
  const HttpResult result =
      client_->post("/v1/chat/completions", request, get_headers());

  ASSERT_FALSE(result.controller_failed) << describe_result(result);
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  EXPECT_EQ(result.content_type, "application/json") << describe_result(result);
  ASSERT_TRUE(result.json.is_object()) << describe_result(result);
  ASSERT_TRUE(result.json.contains("choices"));
  ASSERT_EQ(result.json["choices"].size(), 1);
  ASSERT_TRUE(result.json["choices"][0].contains("message"));
  ASSERT_TRUE(result.json["choices"][0]["message"].contains("role"));
  ASSERT_TRUE(result.json["choices"][0]["message"].contains("content"));
  ASSERT_TRUE(result.json.contains("usage"));
}

// Run these against either backend with --task=embed.
TEST_F(DISABLED_OpenAIServerFeaturesTest, TextEmbeddingBatchPreservesOrder) {
  const nlohmann::json inputs = {{1, 2, 3}, {3, 2}};
  const HttpResult batch =
      client_->post("/v1/embeddings",
                    {{"model", config_.model}, {"input", inputs}},
                    get_headers());
  ASSERT_EQ(batch.status_code, 200) << describe_result(batch);
  ASSERT_EQ(batch.json["data"].size(), inputs.size());
  EXPECT_EQ(batch.json["model"], config_.model);
  int64_t prompt_tokens = 0;
  for (size_t index = 0; index < inputs.size(); ++index) {
    const HttpResult single =
        client_->post("/v1/embeddings",
                      {{"model", config_.model}, {"input", inputs[index]}},
                      get_headers());
    ASSERT_EQ(single.status_code, 200) << describe_result(single);
    const auto& expected = single.json["data"][0]["embedding"];
    const auto& actual = batch.json["data"][index]["embedding"];
    ASSERT_FALSE(expected.empty());
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(batch.json["data"][index]["index"], index);
    for (size_t dim = 0; dim < expected.size(); ++dim) {
      EXPECT_NEAR(actual[dim].get<float>(), expected[dim].get<float>(), 0.01f);
    }
    prompt_tokens += single.json["usage"]["prompt_tokens"].get<int64_t>();
  }
  EXPECT_EQ(batch.json["usage"]["prompt_tokens"], prompt_tokens);
}

TEST_F(DISABLED_OpenAIServerFeaturesTest, TextEmbeddingFormatsAndValidation) {
  const HttpResult encoded = client_->post("/v1/embeddings",
                                           {{"model", config_.model},
                                            {"input", "hello"},
                                            {"encoding_format", "base64"}},
                                           get_headers());
  ASSERT_EQ(encoded.status_code, 200) << describe_result(encoded);
  ASSERT_TRUE(encoded.json["data"][0]["embedding"].is_string());
  EXPECT_FALSE(encoded.json["data"][0]["embedding"].get<std::string>().empty());
  const HttpResult invalid = client_->post(
      "/v1/embeddings", {{"input", nlohmann::json::array()}}, get_headers());
  EXPECT_EQ(invalid.status_code, 400) << describe_result(invalid);
  const HttpResult unknown =
      client_->post("/v1/embeddings",
                    {{"model", "missing-model"}, {"input", "hello"}},
                    get_headers());
  EXPECT_EQ(unknown.status_code, 404) << describe_result(unknown);
}

// Run on VLM with --task=embed --enable_return_mm_full_embeddings=true.
TEST_F(DISABLED_OpenAIServerFeaturesTest,
       FullMultimodalEmbeddingKeepsItsProtocol) {
  const HttpResult text =
      client_->post("/v1/embeddings",
                    {{"model", config_.model}, {"input", "hello"}},
                    get_headers());
  EXPECT_EQ(text.status_code, 400) << describe_result(text);
  const nlohmann::json content = {{{"type", "text"}, {"text", "hello"}}};
  const HttpResult multimodal =
      client_->post("/v1/embeddings",
                    {{"model", config_.model},
                     {"messages", {{{"role", "user"}, {"content", content}}}}},
                    get_headers());
  ASSERT_EQ(multimodal.status_code, 200) << describe_result(multimodal);
  ASSERT_EQ(multimodal.json["data"].size(), 1);
  EXPECT_FALSE(multimodal.json["data"][0]["mm_embeddings"].empty());
}

TEST_F(DISABLED_OpenAIServerFeaturesTest,
       EmbeddingRerankPreservesDocumentIndices) {
  const std::string query = "The capital of France is Paris.";
  const nlohmann::json documents = {"A banana is a fruit.", query};
  const HttpResult result = client_->post("/v1/rerank",
                                          {{"model", config_.model},
                                           {"query", query},
                                           {"documents", documents},
                                           {"top_n", 1}},
                                          get_headers());
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  ASSERT_EQ(result.json["results"].size(), 1);
  EXPECT_EQ(result.json["model"], config_.model);
  EXPECT_EQ(result.json["results"][0]["index"], 1);
  EXPECT_EQ(result.json["results"][0]["document"]["text"], query);
  EXPECT_NEAR(
      result.json["results"][0]["relevance_score"].get<float>(), 1.0f, 0.01f);
}

// Run with --task=generate --enable_qwen3_reranker=true.
TEST_F(DISABLED_OpenAIServerFeaturesTest, LogprobRerankReturnsRequestedTopN) {
  const HttpResult result =
      client_->post("/v1/rerank",
                    {{"model", config_.model},
                     {"query", "The capital of France is "},
                     {"documents", {"Paris.", "London."}},
                     {"top_n", 1}},
                    get_headers());
  ASSERT_EQ(result.status_code, 200) << describe_result(result);
  ASSERT_EQ(result.json["results"].size(), 1);
  EXPECT_EQ(result.json["model"], config_.model);
  const auto& first = result.json["results"][0];
  ASSERT_TRUE(first["index"] == 0 || first["index"] == 1);
  EXPECT_GE(first["relevance_score"].get<float>(), 0.0f);
  EXPECT_LE(first["relevance_score"].get<float>(), 1.0f);
  EXPECT_EQ(first["document"]["text"],
            first["index"] == 0 ? "Paris." : "London.");
}

// Run Python graph models with --enable_vmm_weights=true on the same devices.
TEST_F(DISABLED_OpenAIServerFeaturesTest,
       ForkedModelSleepWakeupPreservesResponses) {
  const char* model_path = std::getenv("XLLM_TEST_FORK_MODEL_PATH");
  const char* master_address = std::getenv("XLLM_TEST_FORK_MASTER_ADDR");
  if (model_path == nullptr || master_address == nullptr) {
    GTEST_SKIP()
        << "Set XLLM_TEST_FORK_MODEL_PATH and XLLM_TEST_FORK_MASTER_ADDR";
  }
  const std::string fork_id =
      std::filesystem::path(model_path).filename().string();
  // Populate reusable prefix blocks before releasing and reusing KV pages.
  std::string prompt;
  for (int32_t index = 0; index < 24; ++index) {
    prompt += "Paris is the capital of France. ";
  }
  prompt += "The capital of France is";
  const nlohmann::json request = {{"model", config_.model},
                                  {"prompt", prompt},
                                  {"max_tokens", 8},
                                  {"temperature", 0.0}};
  const HttpResult original =
      client_->post("/v1/completions", request, get_headers());
  ASSERT_EQ(original.status_code, 200) << describe_result(original);
  const HttpResult forked = client_->post("/fork_master",
                                          {{"model_path", model_path},
                                           {"master_node_addr", master_address},
                                           {"master_status", "DEEP_SLEEP"},
                                           {"nnodes", 1},
                                           {"dp_size", 1}},
                                          get_headers());
  ASSERT_EQ(forked.status_code, 200) << describe_result(forked);
  nlohmann::json fork_request = request;
  fork_request["model"] = fork_id;
  const HttpResult sleeping =
      client_->post("/v1/completions", fork_request, get_headers());
  EXPECT_EQ(sleeping.status_code, 503) << describe_result(sleeping);
  const HttpResult slept = client_->post(
      "/sleep",
      {{"model_id", config_.model}, {"master_status", "DEEP_SLEEP"}},
      get_headers());
  ASSERT_EQ(slept.status_code, 200) << describe_result(slept);
  const HttpResult woken =
      client_->post("/wakeup", {{"model_id", fork_id}}, get_headers());
  ASSERT_EQ(woken.status_code, 200) << describe_result(woken);
  const HttpResult generated =
      client_->post("/v1/completions", fork_request, get_headers());
  ASSERT_EQ(generated.status_code, 200) << describe_result(generated);
  EXPECT_EQ(generated.json["model"], fork_id);
  ASSERT_EQ(generated.json["choices"].size(), 1);
  const char* expected_fork = std::getenv("XLLM_TEST_FORK_EXPECTED_TEXT");
  if (expected_fork != nullptr) {
    EXPECT_EQ(generated.json["choices"][0]["text"], expected_fork);
  }
  const HttpResult sleep_fork =
      client_->post("/sleep",
                    {{"model_id", fork_id}, {"master_status", "DEEP_SLEEP"}},
                    get_headers());
  ASSERT_EQ(sleep_fork.status_code, 200) << describe_result(sleep_fork);
  const HttpResult wake_original =
      client_->post("/wakeup", {{"model_id", config_.model}}, get_headers());
  ASSERT_EQ(wake_original.status_code, 200) << describe_result(wake_original);
  const HttpResult restored =
      client_->post("/v1/completions", request, get_headers());
  ASSERT_EQ(restored.status_code, 200) << describe_result(restored);
  EXPECT_EQ(restored.json["model"], config_.model);
  EXPECT_EQ(restored.json["choices"][0]["text"],
            original.json["choices"][0]["text"]);
  const HttpResult light_sleep = client_->post(
      "/sleep",
      {{"model_id", config_.model}, {"master_status", "LIGHT_SLEEP"}},
      get_headers());
  ASSERT_EQ(light_sleep.status_code, 200) << describe_result(light_sleep);
  const HttpResult light_wakeup =
      client_->post("/wakeup", {{"model_id", config_.model}}, get_headers());
  ASSERT_EQ(light_wakeup.status_code, 200) << describe_result(light_wakeup);
  const HttpResult light_restored =
      client_->post("/v1/completions", request, get_headers());
  ASSERT_EQ(light_restored.status_code, 200) << describe_result(light_restored);
  EXPECT_EQ(light_restored.json["choices"][0]["text"],
            original.json["choices"][0]["text"]);
}

}  // namespace
}  // namespace xllm
