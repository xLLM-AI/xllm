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

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "xllm-omni/core/transport/dit_shared_memory_transport.h"
#include "xllm/core/framework/config/eplb_config.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/transport/shared_memory_transport.h"

namespace xllm_omni {
namespace {

class SharedMemoryOutputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto& execution_config = xllm::ExecutionConfig::get_instance();
    previous_contiguous_ = execution_config.use_contiguous_input_buffer();
    execution_config.use_contiguous_input_buffer(false);
    previous_eplb_ = xllm::EPLBConfig::get_instance().enable_eplb();
    xllm::EPLBConfig::get_instance().enable_eplb(false);
    const std::string prefix =
        "forward_output_" + std::to_string(getpid()) + "_" +
        ::testing::UnitTest::GetInstance()->current_test_info()->name();
    const std::string name = xllm::SharedMemoryTransport::create_unique_name(
        prefix, /*dp_group=*/0, xllm::ForwardType::RAW_OUTPUT, /*rank=*/0);
    bool is_creator = false;
    writer_ = std::make_unique<xllm::SharedMemoryTransport>(
        name, kSegmentBytes, is_creator, xllm::ForwardType::RAW_OUTPUT);
    ASSERT_TRUE(is_creator);
    reader_ = std::make_unique<xllm::SharedMemoryTransport>(
        name, kSegmentBytes, is_creator, xllm::ForwardType::RAW_OUTPUT);
    ASSERT_FALSE(is_creator);
  }

  void TearDown() override {
    reader_.reset();
    writer_.reset();
    xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer(
        previous_contiguous_);
    xllm::EPLBConfig::get_instance().enable_eplb(previous_eplb_);
  }

  uint64_t published_version() const {
    return static_cast<const xllm::ControlMetadata*>(writer_->base_address())
        ->version;
  }

  static constexpr size_t kSegmentBytes = 4096;
  bool previous_contiguous_ = false;
  bool previous_eplb_ = false;
  std::unique_ptr<xllm::SharedMemoryTransport> writer_;
  std::unique_ptr<xllm::SharedMemoryTransport> reader_;
};

TEST_F(SharedMemoryOutputTest, DiTPreservesAudioOnlyOutputAfterSourceMutation) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::tensor({0.25f, -0.5f})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  source.audio_tensors[0].zero_();
  DiTForwardOutput output;
  ASSERT_TRUE(DiTSharedMemoryTransport(*reader_).output_read(output));
  EXPECT_TRUE(output.tensors.empty());
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(
      torch::equal(output.audio_tensors[0], torch::tensor({0.25f, -0.5f})));
}

TEST_F(SharedMemoryOutputTest, EmptyDiTReadClearsPreviousOutput) {
  DiTForwardOutput source;
  source.tensors = {torch::ones({2})};
  source.audio_tensors = {torch::ones({3})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  DiTForwardOutput output;
  ASSERT_TRUE(DiTSharedMemoryTransport(*reader_).output_read(output));
  ASSERT_FALSE(output.tensors.empty());
  ASSERT_TRUE(
      DiTSharedMemoryTransport(*writer_).output_write(DiTForwardOutput()));
  ASSERT_TRUE(DiTSharedMemoryTransport(*reader_).output_read(output));
  EXPECT_TRUE(output.tensors.empty());
  EXPECT_TRUE(output.audio_tensors.empty());
}

TEST_F(SharedMemoryOutputTest, DiTTensorsSurviveOverwriteAndSegmentRelease) {
  const torch::Tensor expected = torch::tensor({1.0f, 2.0f, 3.0f});
  const torch::Tensor expected_audio = torch::tensor({0.25f, -0.5f});
  DiTForwardOutput source;
  source.tensors = {expected};
  source.audio_tensors = {expected_audio};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  DiTForwardOutput output;
  ASSERT_TRUE(DiTSharedMemoryTransport(*reader_).output_read(output));
  ASSERT_EQ(output.tensors.size(), 1);
  source.tensors = {torch::zeros({3})};
  source.audio_tensors = {torch::zeros({2})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  reader_.reset();
  writer_.reset();
  EXPECT_TRUE(torch::equal(output.tensors[0], expected));
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.audio_tensors[0], expected_audio));
}

TEST_F(SharedMemoryOutputTest, OverflowDiTWritePreservesPublishedOutput) {
  DiTForwardOutput valid;
  valid.audio_tensors = {torch::tensor({1.0f})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(valid));
  const uint64_t version = published_version();
  const std::string published(static_cast<const char*>(writer_->base_address()),
                              kSegmentBytes);
  DiTForwardOutput overflow;
  overflow.tensors = {
      torch::ones({static_cast<int64_t>(kSegmentBytes)}, torch::kFloat32)};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(overflow));
  overflow = DiTForwardOutput();
  overflow.audio_tensors = {
      torch::ones({static_cast<int64_t>(kSegmentBytes)}, torch::kFloat32)};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(overflow));
  EXPECT_EQ(
      std::memcmp(writer_->base_address(), published.data(), kSegmentBytes), 0);
  EXPECT_EQ(published_version(), version);
  DiTForwardOutput output;
  ASSERT_TRUE(DiTSharedMemoryTransport(*reader_).output_read(output));
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.audio_tensors[0], valid.audio_tensors[0]));
}

TEST_F(SharedMemoryOutputTest, FailedGenerationWakesReaderWithoutStaleOutput) {
  DiTSharedMemoryTransport writer(*writer_);
  DiTSharedMemoryTransport reader(*reader_);
  DiTForwardOutput source;
  source.tensors = {torch::tensor({1.0f})};
  writer.publish_result(source);
  DiTForwardOutput received;
  ASSERT_TRUE(reader.output_read(received));
  ASSERT_EQ(received.tensors.size(), 1);

  for (const auto& tensor :
       {torch::ones({static_cast<int64_t>(kSegmentBytes)}), torch::Tensor()}) {
    const uint64_t version = published_version();
    source.tensors = {tensor};
    writer.publish_result(source);
    ASSERT_EQ(published_version(), version + 1);
    DiTForwardOutput failed;
    EXPECT_FALSE(reader.output_read(failed));
    EXPECT_TRUE(failed.tensors.empty());
  }

  source.tensors = {torch::tensor({2.0f})};
  writer.publish_result(source);
  ASSERT_TRUE(reader.output_read(received));
  ASSERT_EQ(received.tensors.size(), 1);
  EXPECT_TRUE(torch::equal(received.tensors[0], source.tensors[0]));
}

TEST_F(SharedMemoryOutputTest, InvalidDiTTensorDoesNotPublishOutput) {
  DiTForwardOutput source;
  source.tensors = {torch::Tensor()};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(source));
  source.tensors = {torch::tensor(1.0f)};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(source));
  EXPECT_EQ(published_version(), 0);
}

TEST_F(SharedMemoryOutputTest, InvalidDiTAudioTensorDoesNotPublishOutput) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::Tensor()};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(source));
  source.audio_tensors = {torch::tensor(1.0f)};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(source));
  source.audio_tensors = {torch::ones({2, 2}).transpose(0, 1)};
  EXPECT_FALSE(DiTSharedMemoryTransport(*writer_).output_write(source));
  EXPECT_EQ(published_version(), 0);
}

TEST_F(SharedMemoryOutputTest, MalformedAudioTensorSizeFailsWithoutMutation) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::ones({2})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  // An empty image vector precedes the audio vector and its tensor header.
  constexpr size_t kAudioTensorBytesOffset =
      sizeof(xllm::ControlMetadata) + 3 * sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(bool) + 2 * sizeof(int32_t) + sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(int8_t);
  const uint64_t invalid_bytes = kSegmentBytes;
  std::memcpy(
      static_cast<char*>(writer_->base_address()) + kAudioTensorBytesOffset,
      &invalid_bytes,
      sizeof(invalid_bytes));
  DiTForwardOutput output;
  output.audio_tensors = {torch::tensor({9.0f})};
  EXPECT_FALSE(DiTSharedMemoryTransport(*reader_).output_read(output));
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.audio_tensors[0], torch::tensor({9.0f})));
}

TEST_F(SharedMemoryOutputTest, TokenReaderRejectsDiTOutputWithoutMutation) {
  DiTForwardOutput source;
  source.audio_tensors = {torch::tensor({3.0f})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  xllm::RawForwardOutput output;
  output.prepared_token = 81;
  EXPECT_FALSE(reader_->decoder_output_read(output));
  EXPECT_EQ(output.prepared_token, 81);
}

TEST_F(SharedMemoryOutputTest, MalformedTensorSizeFailsWithoutMutation) {
  DiTForwardOutput source;
  source.tensors = {torch::ones({2})};
  ASSERT_TRUE(DiTSharedMemoryTransport(*writer_).output_write(source));
  // RAW_OUTPUT framing, tensor vector count, rank, shape, and dtype precede
  // the tensor byte count. Corrupt only that count in an otherwise valid frame.
  constexpr size_t kTensorBytesOffset =
      sizeof(xllm::ControlMetadata) + 3 * sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(bool) + sizeof(int32_t) + sizeof(uint64_t) + sizeof(int64_t) +
      sizeof(int8_t);
  char* byte_count =
      static_cast<char*>(writer_->base_address()) + kTensorBytesOffset;
  const uint64_t invalid_bytes = kSegmentBytes;
  std::memcpy(byte_count, &invalid_bytes, sizeof(invalid_bytes));
  DiTForwardOutput output;
  output.audio_tensors = {torch::tensor({9.0f})};
  EXPECT_FALSE(DiTSharedMemoryTransport(*reader_).output_read(output));
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.audio_tensors[0], torch::tensor({9.0f})));
}

TEST_F(SharedMemoryOutputTest, DiTReaderRejectsTokenOutputWithoutMutation) {
  xllm::ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->decoder_output_write(source, {}));
  DiTForwardOutput output;
  output.audio_tensors = {torch::tensor({9.0f})};
  EXPECT_FALSE(DiTSharedMemoryTransport(*reader_).output_read(output));
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.audio_tensors[0], torch::tensor({9.0f})));
}

}  // namespace
}  // namespace xllm_omni
