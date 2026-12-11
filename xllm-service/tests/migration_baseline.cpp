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

#include <glog/logging.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "chat_template/jinja_chat_template.h"
#include "tokenizer/tokenizer_factory.h"
#include "tokenizer/tokenizer_pool.h"

// Explicitly invoked capture tool: model files are supplied by the caller and
// never downloaded by CTest. HTTP capture covers the typed protocol adapters;
// this executable records the production JSON renderer and tokenizer APIs.
int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  CHECK_EQ(argc, 4)
      << "Usage: service_migration_baseline MODEL_PATH CASES_JSON OUTPUT_JSON";
  std::ifstream cases_file(argv[2]);
  CHECK(cases_file.is_open()) << argv[2];
  const nlohmann::ordered_json cases =
      nlohmann::ordered_json::parse(cases_file);
  const int32_t iterations = cases.at("probe_iterations").get<int32_t>();
  CHECK_GT(iterations, 0);

  xllm_service::TokenizerArgs args;
  auto tokenizer =
      xllm_service::TokenizerFactory::create_tokenizer(argv[1], &args);
  xllm_service::TokenizerPool pool(std::move(tokenizer), /*size=*/2);
  xllm_service::JinjaChatTemplate chat_template(args);
  nlohmann::ordered_json result;
  result["schema_version"] = 1;
  result["template_kind"] = "jinja";
  result["cases"] = nlohmann::ordered_json::array();
  for (const auto& item : cases.at("render_cases")) {
    const std::string name = item.at("name").get<std::string>();
    nlohmann::ordered_json messages = item.at("messages");
    const nlohmann::ordered_json tools = item.at("tools");
    const nlohmann::ordered_json kwargs = item.at("chat_template_kwargs");
    auto prompt = chat_template.apply(messages, tools, kwargs);
    CHECK(prompt.has_value()) << name;
    std::vector<int32_t> ids;
    CHECK(pool.encode(*prompt, &ids, chat_template.encode_add_special_tokens()))
        << name;
    nlohmann::ordered_json output = {
        {"name", name},
        {"prompt", *prompt},
        {"token_ids", ids},
        {"add_special_tokens", chat_template.encode_add_special_tokens()},
        {"decoded", pool.decode(ids, /*skip_special_tokens=*/false)},
        {"decoded_skip_special",
         pool.decode(ids, /*skip_special_tokens=*/true)}};
    std::vector<double> render_us;
    std::vector<double> encode_us;
    render_us.reserve(iterations);
    encode_us.reserve(iterations);
    for (int32_t index = 0; index < iterations; ++index) {
      const auto start = std::chrono::steady_clock::now();
      auto rendered = chat_template.apply(messages, tools, kwargs);
      const auto rendered_at = std::chrono::steady_clock::now();
      CHECK(rendered.has_value()) << name;
      CHECK_EQ(*rendered, *prompt) << name;
      std::vector<int32_t> encoded;
      CHECK(pool.encode(
          *rendered, &encoded, chat_template.encode_add_special_tokens()))
          << name;
      const auto encoded_at = std::chrono::steady_clock::now();
      CHECK(encoded == ids) << name;
      render_us.emplace_back(
          std::chrono::duration<double, std::micro>(rendered_at - start)
              .count());
      encode_us.emplace_back(
          std::chrono::duration<double, std::micro>(encoded_at - rendered_at)
              .count());
    }
    output["render_us"] = std::move(render_us);
    output["encode_us"] = std::move(encode_us);
    result["cases"].emplace_back(std::move(output));
  }
  result["tokenizer_cases"] = nlohmann::ordered_json::array();
  for (const auto& item : cases.at("tokenizer_cases")) {
    const std::string text = item.at("text").get<std::string>();
    for (bool add_special_tokens : {false, true}) {
      std::vector<int32_t> ids;
      CHECK(pool.encode(text, &ids, add_special_tokens));
      result["tokenizer_cases"].emplace_back(nlohmann::ordered_json{
          {"text", text},
          {"add_special_tokens", add_special_tokens},
          {"token_ids", ids},
          {"decoded", pool.decode(ids, /*skip_special_tokens=*/false)},
          {"decoded_skip_special",
           pool.decode(ids, /*skip_special_tokens=*/true)}});
    }
  }
  std::ofstream output_file(argv[3]);
  CHECK(output_file.is_open()) << argv[3];
  output_file << result.dump(/*indent=*/2) << '\n';
  output_file.close();
  CHECK(output_file) << "Failed to write " << argv[3];
}
