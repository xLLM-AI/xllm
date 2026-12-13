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

#include "tokenizer/tokenizer.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "tokenizer/tokenizer_factory.h"
#include "tokenizer/tokenizer_pool.h"

namespace xllm_service {
namespace {

// Records the add_special_tokens flag passed to encode.
class RecordingTokenizer : public Tokenizer {
 public:
  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const override {
    last_add_special_tokens = add_special_tokens;
    return true;
  }
  std::string decode(const Slice<int32_t>&, bool) const override { return ""; }
  std::optional<int32_t> token_to_id(const std::string_view&) const override {
    return std::nullopt;
  }
  std::string id_to_token(int32_t) const override { return ""; }
  size_t vocab_size() const override { return 0; }
  std::unique_ptr<Tokenizer> clone() const override { return nullptr; }

  mutable bool last_add_special_tokens = false;
};

}  // namespace

TEST(Tokenizer, EncodeDefaultsToAddingSpecialTokens) {
  RecordingTokenizer tokenizer;
  std::vector<int32_t> ids;
  tokenizer.encode("hi", &ids);
  EXPECT_TRUE(tokenizer.last_add_special_tokens);
}

TEST(Tokenizer, EncodeHonorsExplicitFalse) {
  RecordingTokenizer tokenizer;
  std::vector<int32_t> ids;
  tokenizer.encode("hi", &ids, /*add_special_tokens=*/false);
  EXPECT_FALSE(tokenizer.last_add_special_tokens);
}

TEST(Tokenizer, FastTokenizerPoolPreservesExportedPadding) {
  std::string dir =
      (std::filesystem::temp_directory_path() / "service_tokenizer_XXXXXX")
          .string();
  ASSERT_NE(mkdtemp(dir.data()), nullptr);
  const std::filesystem::path path =
      std::filesystem::path(dir) / "tokenizer.json";
  std::ofstream(path) << R"({
    "version":"1.0",
    "padding":{"strategy":{"Fixed":3},"direction":"Right","pad_to_multiple_of":null,
               "pad_id":0,"pad_type_id":0,"pad_token":"<pad>"},
    "model":{"type":"BPE","vocab":{"<pad>":0,"a":1,"b":2,"ab":3},"merges":["a b"]}
  })";
  TokenizerArgs args;
  FastTokenizer hf(path.string(), xllm::FastTokenizerBackend::HF);
  std::vector<int32_t> expected;
  ASSERT_TRUE(hf.encode("ab", &expected));
  EXPECT_EQ(expected, (std::vector<int32_t>{3, 0, 0}));
  FastTokenizer selected(path.string());
  EXPECT_EQ(selected.backend(), xllm::FastTokenizerBackend::FASTOKENS);
  TokenizerPool fast(TokenizerFactory::create_tokenizer(dir, &args),
                     /*size=*/2);
  for (const std::string& text : std::vector<std::string>{"ab", "ba"}) {
    std::vector<int32_t> ids;
    ASSERT_TRUE(hf.encode(text, &expected));
    ASSERT_TRUE(fast.encode(text, &ids));
    EXPECT_EQ(ids, expected);
    EXPECT_EQ(fast.decode(ids, /*skip_special_tokens=*/false),
              hf.decode(expected, /*skip_special_tokens=*/false));
  }
  // The gateway must retain exported padding on the HF fallback path too.
  std::ofstream(path) << R"({
    "version":"1.0",
    "padding":{"strategy":{"Fixed":3},"direction":"Right","pad_to_multiple_of":null,
               "pad_id":0,"pad_type_id":0,"pad_token":"<pad>"},
    "model":{"type":"WordLevel","vocab":{"<pad>":0,"<unk>":1,"ab":2},"unk_token":"<unk>"}
  })";
  FastTokenizer fallback(path.string());
  ASSERT_EQ(fallback.backend(), xllm::FastTokenizerBackend::HF);
  ASSERT_TRUE(fallback.clone()->encode("ab", &expected));
  EXPECT_EQ(expected, (std::vector<int32_t>{2, 0, 0}));
  std::filesystem::remove(path);
  std::filesystem::remove(dir);
}

}  // namespace xllm_service
