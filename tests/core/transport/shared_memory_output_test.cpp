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
#include <torch/torch.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/transport/shared_memory_transport.h"

namespace xllm {
namespace {

constexpr std::array kTokenOutputMethods = {
    std::pair{&SharedMemoryTransport::llm_output_write,
              &SharedMemoryTransport::llm_output_read},
    std::pair{&SharedMemoryTransport::vlm_output_write,
              &SharedMemoryTransport::vlm_output_read}};

template <typename Value>
void append_wire_value(std::string& frame, const Value& value) {
  frame.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

std::string make_metadata_frame() {
  std::string frame;
  append_wire_value(frame, uint64_t{1});
  const std::string name = "token_tags";
  append_wire_value(frame, static_cast<uint64_t>(name.size()));
  frame.append(name);
  append_wire_value(frame, uint64_t{1});  // tensor rank
  append_wire_value(frame, uint64_t{2});  // tensor dimension
  append_wire_value(frame, static_cast<int8_t>(torch::kInt64));
  append_wire_value(frame, uint64_t{2 * sizeof(int64_t)});
  append_wire_value(frame, int64_t{0});
  append_wire_value(frame, int64_t{1});
  return frame;
}

class SharedMemoryOutputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto& execution_config = ExecutionConfig::get_instance();
    previous_contiguous_ = execution_config.use_contiguous_input_buffer();
    execution_config.use_contiguous_input_buffer(false);
    previous_eplb_ = EPLBConfig::get_instance().enable_eplb();
    EPLBConfig::get_instance().enable_eplb(false);
    const std::string prefix =
        "forward_output_" + std::to_string(getpid()) + "_" +
        ::testing::UnitTest::GetInstance()->current_test_info()->name();
    const std::string name = SharedMemoryTransport::create_unique_name(
        prefix, /*dp_group=*/0, ForwardType::RAW_OUTPUT, /*rank=*/0);
    bool is_creator = false;
    writer_ = std::make_unique<SharedMemoryTransport>(
        name, kSegmentBytes, is_creator, ForwardType::RAW_OUTPUT);
    ASSERT_TRUE(is_creator);
    reader_ = std::make_unique<SharedMemoryTransport>(
        name, kSegmentBytes, is_creator, ForwardType::RAW_OUTPUT);
    ASSERT_FALSE(is_creator);
  }

  void TearDown() override {
    reader_.reset();
    writer_.reset();
    ExecutionConfig::get_instance().use_contiguous_input_buffer(
        previous_contiguous_);
    EPLBConfig::get_instance().enable_eplb(previous_eplb_);
  }

  uint64_t published_version() const {
    return static_cast<const ControlMetadata*>(writer_->base_address())
        ->version;
  }

  void replace_empty_token_metadata(const std::string& metadata_frame) {
    ASSERT_GE(metadata_frame.size(), sizeof(uint64_t));
    ASSERT_LE(kTokenMetadataOffset + metadata_frame.size(), kSegmentBytes);
    char* metadata =
        static_cast<char*>(writer_->base_address()) + kTokenMetadataOffset;
    std::memmove(metadata + metadata_frame.size(),
                 metadata + sizeof(uint64_t),
                 kSegmentBytes - kTokenMetadataOffset - metadata_frame.size());
    std::memcpy(metadata, metadata_frame.data(), metadata_frame.size());
  }

  // One ordinary token without probabilities, embeddings, or MM tensors.
  static constexpr size_t kTokenMetadataOffset =
      sizeof(ControlMetadata) + 5 * sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(bool) + sizeof(int32_t);
  static constexpr size_t kSegmentBytes = 4096;
  bool previous_contiguous_ = false;
  bool previous_eplb_ = false;
  std::unique_ptr<SharedMemoryTransport> writer_;
  std::unique_ptr<SharedMemoryTransport> reader_;
};

TEST_F(SharedMemoryOutputTest, PreservesEagleDraftInputAlongsideTargetToken) {
  ForwardOutput source;
  auto& sample = source.sample_output;
  sample.next_tokens =
      torch::tensor(/*values=*/{10, 20}, /*options=*/torch::kInt64);
  sample.eagle_draft_input_ = {
      torch::tensor(/*values=*/{11, 21}, /*options=*/torch::kInt32),
      torch::tensor(/*values=*/{{1.0f}, {2.0f}}),
      torch::tensor(/*values=*/{{0.5f, 0.25f}, {0.25f, 0.5f}})};

  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  RawForwardOutput result;
  ASSERT_TRUE(reader_->llm_output_read(result));
  ASSERT_EQ(result.outputs.size(), 2);
  for (int64_t sequence_index = 0; sequence_index < 2; ++sequence_index) {
    const auto& output = result.outputs[sequence_index];
    ASSERT_EQ(output.tokens.size(), 1);
    EXPECT_EQ(output.tokens.front().id,
              sample.next_tokens[sequence_index].item<int64_t>());
    const auto& draft_input = output.eagle_draft_input_;
    EXPECT_EQ(draft_input.draft_token_ids_.item<int32_t>(),
              sample.eagle_draft_input_.draft_token_ids_[sequence_index]
                  .item<int32_t>());
    EXPECT_TRUE(torch::equal(
        draft_input.draft_hidden_states_.squeeze(/*dim=*/0),
        sample.eagle_draft_input_.draft_hidden_states_[sequence_index]));
    EXPECT_TRUE(
        torch::equal(draft_input.draft_logits_.squeeze(/*dim=*/0),
                     sample.eagle_draft_input_.draft_logits_[sequence_index]));
  }
}

TEST_F(SharedMemoryOutputTest, LlmPreservesSpeculativeTokensAndJsonErrors) {
  ForwardOutput source;
  source.sample_output.next_tokens =
      torch::tensor({{10, 11, -1}, {20, 21, 22}}, torch::kInt64);
  source.sample_output.logprobs =
      torch::tensor({{-0.1f, -0.2f, -0.3f}, {-0.4f, -0.5f, -0.6f}});
  source.sample_output.embeddings =
      torch::arange(12, torch::kFloat32).reshape({2, 3, 2});
  source.json_object_errors = {{"request#0", "invalid prior token"}};
  ASSERT_TRUE(writer_->llm_output_write(source, {{1, 3}, {2, 3}}));

  RawForwardOutput output;
  ASSERT_TRUE(reader_->llm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 2);
  ASSERT_EQ(output.outputs[0].tokens.size(), 2);
  EXPECT_EQ(output.outputs[0].tokens[1].id, 11);
  EXPECT_FLOAT_EQ(output.outputs[0].tokens[1].logprob.value(), -0.2f);
  EXPECT_EQ(output.outputs[0].tokens[1].embeddings,
            (std::vector<float>{2.0f, 3.0f}));
  EXPECT_EQ(output.outputs[1].tokens.size(), 3);
  EXPECT_EQ(
      output.outputs[0].speculative_token_stats.num_accepted_draft_tokens_, 1);
  EXPECT_EQ(output.outputs[1].speculative_token_stats.proposed_tokens, 3);
  ASSERT_EQ(output.json_object_errors.size(), 1);
  EXPECT_EQ(output.json_object_errors[0].sample_sequence_id, "request#0");
  EXPECT_EQ(output.json_object_errors[0].message, "invalid prior token");
}

TEST_F(SharedMemoryOutputTest, VlmPreservesMultimodalOutputAndTopTokens) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  source.sample_output.logprobs = torch::tensor({-0.5f});
  source.sample_output.top_tokens = torch::tensor({{7, 9}}, torch::kInt64);
  source.sample_output.top_logprobs = torch::tensor({{-0.5f, -0.8f}});
  source.sample_output.mm_embeddings = {{torch::tensor({1.0f, 2.0f})}};
  ASSERT_TRUE(writer_->vlm_output_write(source, {}));

  RawForwardOutput output;
  ASSERT_TRUE(reader_->vlm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  ASSERT_EQ(output.outputs[0].tokens.size(), 1);
  EXPECT_EQ(output.outputs[0].tokens[0].id, 7);
  EXPECT_EQ(output.outputs[0].tokens[0].top_tokens,
            (std::vector<int64_t>{7, 9}));
  EXPECT_EQ(output.outputs[0].tokens[0].top_logprobs,
            (std::vector<float>{-0.5f, -0.8f}));
  ASSERT_EQ(output.outputs[0].mm_embeddings.size(), 1);
  EXPECT_TRUE(torch::equal(output.outputs[0].mm_embeddings[0],
                           source.sample_output.mm_embeddings[0][0]));
}

TEST_F(SharedMemoryOutputTest,
       TokenDomainsPreserveCombinedOutputAfterSourceMutation) {
  for (const auto& [write, read] : kTokenOutputMethods) {
    ForwardOutput source;
    source.sample_output.next_tokens =
        torch::tensor({{10, -1, 99}, {20, 21, 22}}, torch::kInt64);
    source.sample_output.logprobs =
        torch::tensor({{-0.1f, -0.2f, -0.3f}, {-0.4f, -0.5f, -0.6f}});
    source.sample_output.top_tokens =
        torch::arange(12, torch::kInt64).reshape({2, 3, 2});
    source.sample_output.top_logprobs =
        torch::arange(12, torch::kFloat32).reshape({2, 3, 2}) * -0.1f;
    source.sample_output.embeddings =
        torch::arange(18, torch::kFloat32).reshape({2, 3, 3});
    source.sample_output.mm_embeddings = {
        {torch::tensor({1.0f, 2.0f}), torch::empty({0, 3})}};
    source.expert_load_data = torch::tensor({{1, 2}, {3, 4}}, torch::kInt64);

    source.json_object_errors = {{"request#0", "invalid prior token"}};
    source.prepared_token = 45;
    ASSERT_TRUE((writer_.get()->*write)(source, {{0, 3}, {2, 3}}));

    source.sample_output.next_tokens.fill_(-1);
    source.sample_output.top_tokens.zero_();
    source.sample_output.top_logprobs.zero_();
    source.sample_output.embeddings.zero_();
    source.sample_output.mm_embeddings.clear();
    source.expert_load_data.zero_();

    source.json_object_errors.clear();

    RawForwardOutput output;
    ASSERT_TRUE((reader_.get()->*read)(output));
    ASSERT_EQ(output.outputs.size(), 2);
    ASSERT_EQ(output.outputs[0].tokens.size(), 1);
    EXPECT_EQ(output.outputs[0].tokens[0].id, 10);
    ASSERT_EQ(output.outputs[1].tokens.size(), 3);
    const RawToken& token = output.outputs[1].tokens[1];
    EXPECT_EQ(token.id, 21);
    EXPECT_FLOAT_EQ(token.logprob.value(), -0.5f);
    EXPECT_EQ(token.top_tokens, (std::vector<int64_t>{8, 9}));
    ASSERT_EQ(token.top_logprobs.size(), 2);
    EXPECT_FLOAT_EQ(token.top_logprobs[0], -0.8f);
    EXPECT_FLOAT_EQ(token.top_logprobs[1], -0.9f);
    EXPECT_EQ(token.embeddings, (std::vector<float>{12.0f, 13.0f, 14.0f}));
    ASSERT_EQ(output.outputs[0].mm_embeddings.size(), 2);
    EXPECT_TRUE(torch::equal(output.outputs[0].mm_embeddings[0],
                             torch::tensor({1.0f, 2.0f})));
    EXPECT_EQ(output.outputs[0].mm_embeddings[1].sizes().vec(),
              (std::vector<int64_t>{0, 3}));
    EXPECT_TRUE(output.outputs[1].mm_embeddings.empty());
    EXPECT_EQ(
        output.outputs[1].speculative_token_stats.num_accepted_draft_tokens_,
        2);
    EXPECT_EQ(output.outputs[1].speculative_token_stats.proposed_tokens, 3);
    EXPECT_EQ(output.expert_load_data, (std::vector<int64_t>{1, 2, 3, 4}));

    ASSERT_EQ(output.json_object_errors.size(), 1);
    EXPECT_EQ(output.json_object_errors[0].message, "invalid prior token");
    EXPECT_EQ(output.prepared_token, 45);
  }
}

TEST_F(SharedMemoryOutputTest, EplbPayloadSurvivesGlobalConfigurationChanges) {
  for (bool global_enabled : {false, true}) {
    SCOPED_TRACE(global_enabled);
    for (bool has_sampled_tokens : {false, true}) {
      SCOPED_TRACE(has_sampled_tokens);
      for (const auto& [write, read] : kTokenOutputMethods) {
        EPLBConfig::get_instance().enable_eplb(global_enabled);
        ForwardOutput source;
        if (has_sampled_tokens) {
          source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
        }
        source.expert_load_data =
            torch::tensor({{0, 2}, {3, 0}}, torch::kInt64);
        source.prepared_token = 0;
        ASSERT_TRUE((writer_.get()->*write)(source, {}));
        source.expert_load_data.zero_();
        source.prepared_token = -1;
        EPLBConfig::get_instance().enable_eplb(!global_enabled);

        RawForwardOutput output;
        ASSERT_TRUE((reader_.get()->*read)(output));
        EXPECT_EQ(output.outputs.size(), has_sampled_tokens ? 1 : 0);
        EXPECT_EQ(output.expert_load_data, (std::vector<int64_t>{0, 2, 3, 0}));
        EXPECT_EQ(output.prepared_token, 0);
      }
    }
  }
}

TEST_F(SharedMemoryOutputTest, EplbTokensAndDefaultsDoNotRequireExpertLoads) {
  EPLBConfig::get_instance().enable_eplb(true);
  for (bool has_sampled_tokens : {false, true}) {
    SCOPED_TRACE(has_sampled_tokens);
    for (int64_t prepared_token : {-1, 42}) {
      SCOPED_TRACE(prepared_token);
      for (const auto& [write, read] : kTokenOutputMethods) {
        ForwardOutput source;
        if (has_sampled_tokens) {
          source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
        }
        source.prepared_token = prepared_token;
        ASSERT_TRUE((writer_.get()->*write)(source, {}));
        RawForwardOutput output;
        output.prepared_token = 81;
        output.expert_load_data = {9};
        ASSERT_TRUE((reader_.get()->*read)(output));
        EXPECT_EQ(output.outputs.size(), has_sampled_tokens ? 1 : 0);
        EXPECT_TRUE(output.expert_load_data.empty());
        EXPECT_EQ(output.prepared_token, prepared_token);
      }
    }
  }
}

TEST_F(SharedMemoryOutputTest,
       OversizedTokenFieldsPreserveEveryPublishedPayloadByte) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  const std::string published(static_cast<const char*>(writer_->base_address()),
                              kSegmentBytes);
  for (const auto& methods : kTokenOutputMethods) {
    const auto write = methods.first;
    ForwardOutput overflow;
    overflow.sample_output.embeddings =
        torch::ones({1, static_cast<int64_t>(kSegmentBytes)}, torch::kFloat32);
    EXPECT_FALSE((writer_.get()->*write)(overflow, {}));
    EXPECT_EQ(
        std::memcmp(writer_->base_address(), published.data(), kSegmentBytes),
        0);

    overflow = ForwardOutput();
    overflow.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
    overflow.sample_output.logprobs = torch::tensor({-0.5f});
    overflow.sample_output.top_tokens =
        torch::zeros({1, static_cast<int64_t>(kSegmentBytes)}, torch::kInt64);
    overflow.sample_output.top_logprobs =
        torch::zeros({1, static_cast<int64_t>(kSegmentBytes)}, torch::kFloat32);
    EXPECT_FALSE((writer_.get()->*write)(overflow, {}));
    EXPECT_EQ(
        std::memcmp(writer_->base_address(), published.data(), kSegmentBytes),
        0);

    overflow = ForwardOutput();
    overflow.expert_load_data =
        torch::ones({static_cast<int64_t>(kSegmentBytes)}, torch::kInt64);
    EXPECT_FALSE((writer_.get()->*write)(overflow, {}));
    EXPECT_EQ(
        std::memcmp(writer_->base_address(), published.data(), kSegmentBytes),
        0);
  }
  RawForwardOutput output;
  ASSERT_TRUE(reader_->llm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  EXPECT_EQ(output.outputs[0].tokens[0].id, 7);
}

TEST_F(SharedMemoryOutputTest,
       TokenDomainsReadOwnedMetadataWithCompatibleRowFraming) {
  RawForwardOutput output;
  const torch::Tensor expected_tags = torch::tensor({0, 1}, torch::kInt64);
  for (const auto& [write, read] : kTokenOutputMethods) {
    ForwardOutput source;
    source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
    source.prepared_token = 45;
    ASSERT_TRUE((writer_.get()->*write)(source, {{2, 3}}));
    uint64_t metadata_count = 1;
    std::memcpy(&metadata_count,
                static_cast<const char*>(writer_->base_address()) +
                    kTokenMetadataOffset,
                sizeof(metadata_count));
    EXPECT_EQ(metadata_count, 0);
    replace_empty_token_metadata(make_metadata_frame());
    ASSERT_TRUE((reader_.get()->*read)(output));
    ASSERT_EQ(output.outputs.size(), 1);
    EXPECT_EQ(output.outputs[0].tokens[0].id, 7);
    ASSERT_EQ(output.outputs[0].mm_embeddings_metadata.size(), 1);
    EXPECT_TRUE(
        torch::equal(output.outputs[0].mm_embeddings_metadata.at("token_tags"),
                     expected_tags));
    EXPECT_EQ(
        output.outputs[0].speculative_token_stats.num_accepted_draft_tokens_,
        2);
    EXPECT_EQ(output.outputs[0].speculative_token_stats.proposed_tokens, 3);
    EXPECT_EQ(output.prepared_token, 45);

    ASSERT_TRUE((writer_.get()->*write)(ForwardOutput(), {}));
    RawForwardOutput empty;
    ASSERT_TRUE((reader_.get()->*read)(empty));
    EXPECT_TRUE(empty.outputs.empty());
    EXPECT_TRUE(
        torch::equal(output.outputs[0].mm_embeddings_metadata.at("token_tags"),
                     expected_tags));
  }
  reader_.reset();
  writer_.reset();
  EXPECT_TRUE(
      torch::equal(output.outputs[0].mm_embeddings_metadata.at("token_tags"),
                   expected_tags));
}

TEST_F(SharedMemoryOutputTest,
       MalformedMetadataFieldsFailWithoutMutatingOutput) {
  const std::array<size_t, 3> malformed_offsets = {
      0, sizeof(uint64_t), make_metadata_frame().size() - 3 * sizeof(uint64_t)};
  for (const auto& [write, read] : kTokenOutputMethods) {
    for (size_t offset : malformed_offsets) {
      ForwardOutput source;
      source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
      ASSERT_TRUE((writer_.get()->*write)(source, {}));
      std::string metadata_frame = make_metadata_frame();
      const uint64_t invalid_size = std::numeric_limits<uint64_t>::max();
      std::memcpy(
          metadata_frame.data() + offset, &invalid_size, sizeof(invalid_size));
      replace_empty_token_metadata(metadata_frame);
      RawForwardOutput output;
      output.prepared_token = 81;
      EXPECT_FALSE((reader_.get()->*read)(output));
      EXPECT_TRUE(output.outputs.empty());
      EXPECT_EQ(output.prepared_token, 81);
    }
  }
}

TEST_F(SharedMemoryOutputTest, MetadataFramingIsIncludedInTokenCapacityChecks) {
  // This embedding fits only when the required metadata count is omitted.
  constexpr size_t kFixedFrameBytes = 8 * sizeof(uint64_t) +
                                      4 * sizeof(int64_t) + 2 * sizeof(bool) +
                                      sizeof(int32_t);
  const int64_t embedding_width = static_cast<int64_t>(
      (kSegmentBytes - sizeof(ControlMetadata) - kFixedFrameBytes) /
          sizeof(float) +
      1);
  for (const auto& methods : kTokenOutputMethods) {
    const auto write = methods.first;
    ForwardOutput valid;
    valid.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
    ASSERT_TRUE((writer_.get()->*write)(valid, {}));
    const std::string published(
        static_cast<const char*>(writer_->base_address()), kSegmentBytes);
    ForwardOutput overflow;
    overflow.sample_output.embeddings =
        torch::ones({1, embedding_width}, torch::kFloat32);
    EXPECT_FALSE((writer_.get()->*write)(overflow, {}));
    EXPECT_EQ(
        std::memcmp(writer_->base_address(), published.data(), kSegmentBytes),
        0);
  }
}

TEST_F(SharedMemoryOutputTest, TokenDomainsRejectAudioWithoutPublishing) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  const std::string published(static_cast<const char*>(writer_->base_address()),
                              kSegmentBytes);
  source.dit_forward_output.audio_tensors = {torch::ones({2})};
  for (const auto& methods : kTokenOutputMethods) {
    EXPECT_FALSE((writer_.get()->*methods.first)(source, {}));
    EXPECT_EQ(
        std::memcmp(writer_->base_address(), published.data(), kSegmentBytes),
        0);
  }
}

TEST_F(SharedMemoryOutputTest,
       VlmPreservesSpeculativeTokensWithMultimodalOutput) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({{7, 8, -1}}, torch::kInt64);
  source.sample_output.mm_embeddings = {{torch::tensor({1.0f, 2.0f})}};
  ASSERT_TRUE(writer_->vlm_output_write(source, {{1, 3}}));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->vlm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  ASSERT_EQ(output.outputs[0].tokens.size(), 2);
  EXPECT_EQ(output.outputs[0].tokens[1].id, 8);
  EXPECT_EQ(output.outputs[0].speculative_token_stats.proposed_tokens, 3);
  ASSERT_EQ(output.outputs[0].mm_embeddings.size(), 1);
  EXPECT_TRUE(torch::equal(output.outputs[0].mm_embeddings[0],
                           source.sample_output.mm_embeddings[0][0]));
}

TEST_F(SharedMemoryOutputTest,
       VlmEmptySpeculativeColumnsPreserveMultimodalRows) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::empty({1, 0}, torch::kInt64);
  source.sample_output.mm_embeddings = {{torch::tensor({1.0f, 2.0f})}};
  ASSERT_TRUE(writer_->vlm_output_write(source, {}));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->vlm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  EXPECT_TRUE(output.outputs[0].tokens.empty());
  ASSERT_EQ(output.outputs[0].mm_embeddings.size(), 1);
  EXPECT_TRUE(torch::equal(output.outputs[0].mm_embeddings[0],
                           source.sample_output.mm_embeddings[0][0]));
}

TEST_F(SharedMemoryOutputTest, VlmEmptyTokenVectorPreservesMultimodalRows) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::empty({0}, torch::kInt32);
  source.sample_output.mm_embeddings = {{torch::tensor({1.0f, 2.0f})}};
  ASSERT_TRUE(writer_->vlm_output_write(source, {}));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->vlm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  ASSERT_EQ(output.outputs[0].tokens.size(), 1);
  EXPECT_EQ(output.outputs[0].tokens[0].id, -1);
  ASSERT_EQ(output.outputs[0].mm_embeddings.size(), 1);
  EXPECT_TRUE(torch::equal(output.outputs[0].mm_embeddings[0],
                           source.sample_output.mm_embeddings[0][0]));
}

TEST_F(SharedMemoryOutputTest, EmptyTokenOutputClearsPreviousPayload) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->llm_output_read(output));
  ASSERT_FALSE(output.outputs.empty());
  ASSERT_TRUE(writer_->llm_output_write(ForwardOutput(), {}));
  ASSERT_TRUE(reader_->llm_output_read(output));
  EXPECT_TRUE(output.outputs.empty());
  EXPECT_TRUE(output.json_object_errors.empty());
  EXPECT_TRUE(output.expert_load_data.empty());
  EXPECT_EQ(output.prepared_token, -1);
}

TEST_F(SharedMemoryOutputTest, DiTPreservesTextOnlyOutput) {
  DiTForwardOutput source;
  source.text_output = {"diffusion text", ""};
  ASSERT_TRUE(writer_->dit_output_write(source));

  RawForwardOutput output;
  ASSERT_TRUE(reader_->dit_output_read(output));
  EXPECT_TRUE(output.outputs.empty());
  EXPECT_TRUE(output.dit_forward_output.tensors.empty());
  EXPECT_EQ(output.dit_forward_output.text_output, source.text_output);
}

TEST_F(SharedMemoryOutputTest, DiTPreservesAudioOnlyOutputAfterSourceMutation) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::tensor({0.25f, -0.5f})};
  ASSERT_TRUE(writer_->dit_output_write(source));
  source.audio_tensors[0].zero_();
  RawForwardOutput output;
  ASSERT_TRUE(reader_->dit_output_read(output));
  EXPECT_TRUE(output.dit_forward_output.tensors.empty());
  EXPECT_TRUE(output.dit_forward_output.text_output.empty());
  ASSERT_EQ(output.dit_forward_output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.dit_forward_output.audio_tensors[0],
                           torch::tensor({0.25f, -0.5f})));
}

TEST_F(SharedMemoryOutputTest, LlmAllowsMissingExpertDataWhenEplbIsEnabled) {
  EPLBConfig::get_instance().enable_eplb(true);
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  source.prepared_token = 81;
  ASSERT_TRUE(writer_->llm_output_write(source, {}));

  RawForwardOutput output;
  ASSERT_TRUE(reader_->llm_output_read(output));
  EXPECT_TRUE(output.expert_load_data.empty());
  EXPECT_EQ(output.prepared_token, 81);
}

TEST_F(SharedMemoryOutputTest, VlmPreservesEplbExpertLoads) {
  EPLBConfig::get_instance().enable_eplb(true);
  ForwardOutput source;
  source.expert_load_data = torch::tensor({{1, 2}, {3, 4}}, torch::kInt64);
  source.prepared_token = 19;
  ASSERT_TRUE(writer_->vlm_output_write(source, {}));

  RawForwardOutput output;
  ASSERT_TRUE(reader_->vlm_output_read(output));
  EXPECT_EQ(output.expert_load_data, (std::vector<int64_t>{1, 2, 3, 4}));
  EXPECT_EQ(output.prepared_token, 19);
}

TEST_F(SharedMemoryOutputTest, TokenReadsClearPreviousDiTData) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  RawForwardOutput output;
  output.dit_forward_output.text_output = {"old text"};
  output.dit_forward_output.tensors = {torch::ones({2})};

  output.json_object_errors = {{"old", "old error"}};
  ASSERT_TRUE(reader_->llm_output_read(output));
  EXPECT_TRUE(output.dit_forward_output.text_output.empty());
  EXPECT_TRUE(output.dit_forward_output.tensors.empty());

  EXPECT_TRUE(output.json_object_errors.empty());
}

TEST_F(SharedMemoryOutputTest, EmptyDiTReadClearsPreviousOutput) {
  DiTForwardOutput source;
  source.text_output = {"first output"};
  source.tensors = {torch::ones({2})};
  source.audio_tensors = {torch::ones({3})};
  ASSERT_TRUE(writer_->dit_output_write(source));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->dit_output_read(output));
  ASSERT_FALSE(output.dit_forward_output.tensors.empty());
  ASSERT_TRUE(writer_->dit_output_write(DiTForwardOutput()));
  ASSERT_TRUE(reader_->dit_output_read(output));
  EXPECT_TRUE(output.dit_forward_output.text_output.empty());
  EXPECT_TRUE(output.dit_forward_output.tensors.empty());
  EXPECT_TRUE(output.dit_forward_output.audio_tensors.empty());
}

TEST_F(SharedMemoryOutputTest, DiTTensorsSurviveOverwriteAndSegmentRelease) {
  const torch::Tensor expected = torch::tensor({1.0f, 2.0f, 3.0f});
  const torch::Tensor expected_audio = torch::tensor({0.25f, -0.5f});
  DiTForwardOutput source;
  source.tensors = {expected};
  source.audio_tensors = {expected_audio};
  source.text_output = {"first"};
  ASSERT_TRUE(writer_->dit_output_write(source));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->dit_output_read(output));
  ASSERT_EQ(output.dit_forward_output.tensors.size(), 1);
  source.tensors = {torch::zeros({3})};
  source.audio_tensors = {torch::zeros({2})};
  source.text_output = {"other"};
  ASSERT_TRUE(writer_->dit_output_write(source));
  reader_.reset();
  writer_.reset();
  EXPECT_TRUE(torch::equal(output.dit_forward_output.tensors[0], expected));
  ASSERT_EQ(output.dit_forward_output.audio_tensors.size(), 1);
  EXPECT_TRUE(
      torch::equal(output.dit_forward_output.audio_tensors[0], expected_audio));
  EXPECT_EQ(output.dit_forward_output.text_output,
            (std::vector<std::string>{"first"}));
}

TEST_F(SharedMemoryOutputTest, VlmTensorsSurviveSubsequentOutputWrites) {
  const torch::Tensor expected = torch::tensor({1.0f, 2.0f});
  ForwardOutput source;
  source.sample_output.mm_embeddings = {{expected}};
  ASSERT_TRUE(writer_->vlm_output_write(source, {}));
  RawForwardOutput output;
  ASSERT_TRUE(reader_->vlm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  ASSERT_EQ(output.outputs[0].mm_embeddings.size(), 1);
  source.sample_output.mm_embeddings = {{torch::zeros({2})}};
  ASSERT_TRUE(writer_->vlm_output_write(source, {}));
  EXPECT_TRUE(torch::equal(output.outputs[0].mm_embeddings[0], expected));
}

TEST_F(SharedMemoryOutputTest, OverflowDiTWritePreservesPublishedOutput) {
  DiTForwardOutput valid;
  valid.text_output = {"first"};
  ASSERT_TRUE(writer_->dit_output_write(valid));
  const uint64_t version = published_version();
  const std::string published(static_cast<const char*>(writer_->base_address()),
                              kSegmentBytes);
  DiTForwardOutput overflow;
  overflow.text_output = {std::string(kSegmentBytes, 'x')};
  EXPECT_FALSE(writer_->dit_output_write(overflow));
  overflow = DiTForwardOutput();
  overflow.audio_tensors = {
      torch::ones({static_cast<int64_t>(kSegmentBytes)}, torch::kFloat32)};
  EXPECT_FALSE(writer_->dit_output_write(overflow));
  EXPECT_EQ(
      std::memcmp(writer_->base_address(), published.data(), kSegmentBytes), 0);
  EXPECT_EQ(published_version(), version);
  RawForwardOutput output;
  ASSERT_TRUE(reader_->dit_output_read(output));
  EXPECT_EQ(output.dit_forward_output.text_output, valid.text_output);
}

TEST_F(SharedMemoryOutputTest, InvalidDiTTensorDoesNotPublishOutput) {
  DiTForwardOutput source;
  source.tensors = {torch::Tensor()};
  EXPECT_FALSE(writer_->dit_output_write(source));
  source.tensors = {torch::tensor(1.0f)};
  EXPECT_FALSE(writer_->dit_output_write(source));
  EXPECT_EQ(published_version(), 0);
}

TEST_F(SharedMemoryOutputTest, InvalidDiTAudioTensorDoesNotPublishOutput) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::Tensor()};
  EXPECT_FALSE(writer_->dit_output_write(source));
  source.audio_tensors = {torch::tensor(1.0f)};
  EXPECT_FALSE(writer_->dit_output_write(source));
  source.audio_tensors = {torch::ones({2, 2}).transpose(0, 1)};
  EXPECT_FALSE(writer_->dit_output_write(source));
  EXPECT_EQ(published_version(), 0);
}

TEST_F(SharedMemoryOutputTest, MalformedAudioTensorSizeFailsWithoutMutation) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::ones({2})};
  ASSERT_TRUE(writer_->dit_output_write(source));
  // Empty image/text vectors precede the audio vector and its tensor header.
  constexpr size_t kAudioTensorBytesOffset =
      sizeof(ControlMetadata) + 3 * sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(bool) + 2 * sizeof(int32_t) + 2 * sizeof(uint64_t) +
      sizeof(int64_t) + sizeof(int8_t);
  const uint64_t invalid_bytes = kSegmentBytes;
  std::memcpy(
      static_cast<char*>(writer_->base_address()) + kAudioTensorBytesOffset,
      &invalid_bytes,
      sizeof(invalid_bytes));
  RawForwardOutput output;
  output.dit_forward_output.text_output = {"previous"};
  EXPECT_FALSE(reader_->dit_output_read(output));
  EXPECT_EQ(output.dit_forward_output.text_output,
            (std::vector<std::string>{"previous"}));
}

TEST_F(SharedMemoryOutputTest, TokenReaderRejectsDiTOutputWithoutMutation) {
  DiTForwardOutput source;
  source.text_output = {"diffusion"};
  ASSERT_TRUE(writer_->dit_output_write(source));
  RawForwardOutput output;
  output.prepared_token = 81;
  EXPECT_FALSE(reader_->vlm_output_read(output));
  EXPECT_EQ(output.prepared_token, 81);
}

TEST_F(SharedMemoryOutputTest,
       MalformedReadAllowsSubsequentOutputToBeConsumed) {
  ASSERT_TRUE(writer_->llm_output_write(ForwardOutput(), {}));
  const uint64_t invalid_count = std::numeric_limits<uint64_t>::max();
  char* payload =
      static_cast<char*>(writer_->base_address()) + sizeof(ControlMetadata);
  std::memcpy(payload, &invalid_count, sizeof(invalid_count));
  RawForwardOutput output;
  EXPECT_FALSE(reader_->llm_output_read(output));
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  ASSERT_TRUE(reader_->llm_output_read(output));
  ASSERT_EQ(output.outputs.size(), 1);
  EXPECT_EQ(output.outputs[0].tokens[0].id, 7);
}

TEST_F(SharedMemoryOutputTest, MalformedTensorSizeFailsWithoutMutation) {
  DiTForwardOutput source;
  source.tensors = {torch::ones({2})};
  ASSERT_TRUE(writer_->dit_output_write(source));
  // RAW_OUTPUT framing, tensor vector count, rank, shape, and dtype precede
  // the tensor byte count. Corrupt only that count in an otherwise valid frame.
  constexpr size_t kTensorBytesOffset =
      sizeof(ControlMetadata) + 3 * sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(bool) + sizeof(int32_t) + sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(int8_t);
  char* byte_count =
      static_cast<char*>(writer_->base_address()) + kTensorBytesOffset;
  const uint64_t invalid_bytes = kSegmentBytes;
  std::memcpy(byte_count, &invalid_bytes, sizeof(invalid_bytes));
  RawForwardOutput output;
  output.dit_forward_output.text_output = {"previous"};
  EXPECT_FALSE(reader_->dit_output_read(output));
  EXPECT_EQ(output.dit_forward_output.text_output,
            (std::vector<std::string>{"previous"}));
}

TEST_F(SharedMemoryOutputTest,
       ZeroSpeculativeRowsRejectMultimodalRowsWithoutPublishing) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::empty({0, 2}, torch::kInt64);
  source.sample_output.mm_embeddings = {{torch::tensor({1.0f})}};
  EXPECT_FALSE(writer_->llm_output_write(source, {}));
  EXPECT_FALSE(writer_->vlm_output_write(source, {}));
  EXPECT_EQ(published_version(), 0);
}

TEST_F(SharedMemoryOutputTest, InvalidTokenWritesPreservePublishedOutput) {
  ForwardOutput valid;
  valid.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(valid, {}));
  const uint64_t version = published_version();
  ForwardOutput invalid = valid;
  invalid.sample_output.logprobs = torch::tensor({-0.5f, -0.2f});
  EXPECT_FALSE(writer_->llm_output_write(invalid, {}));
  invalid = valid;
  invalid.sample_output.mm_embeddings = {{torch::Tensor()}};
  EXPECT_FALSE(writer_->vlm_output_write(invalid, {}));
  EXPECT_EQ(published_version(), version);
  RawForwardOutput output;
  ASSERT_TRUE(reader_->llm_output_read(output));
  EXPECT_EQ(output.outputs[0].tokens[0].id, 7);
}

TEST_F(SharedMemoryOutputTest, DiTReaderRejectsTokenOutputWithoutMutation) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  RawForwardOutput output;
  output.dit_forward_output.text_output = {"previous"};
  EXPECT_FALSE(reader_->dit_output_read(output));
  EXPECT_EQ(output.dit_forward_output.text_output,
            (std::vector<std::string>{"previous"}));
}

TEST_F(SharedMemoryOutputTest, MalformedCountFailsWithoutMutation) {
  ForwardOutput source;
  ASSERT_TRUE(writer_->llm_output_write(source, {}));
  const uint64_t invalid_count = std::numeric_limits<uint64_t>::max();
  char* payload =
      static_cast<char*>(writer_->base_address()) + sizeof(ControlMetadata);
  std::memcpy(payload, &invalid_count, sizeof(invalid_count));
  RawForwardOutput output;
  output.prepared_token = 81;
  EXPECT_FALSE(reader_->llm_output_read(output));
  EXPECT_EQ(output.prepared_token, 81);
}

}  // namespace
}  // namespace xllm
