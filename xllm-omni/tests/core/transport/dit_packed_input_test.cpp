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

#include <chrono>
#include <cstring>
#include <future>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "xllm-omni/core/transport/dit_shared_memory_transport.h"
#include "xllm-omni/proto/dit.pb.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/runtime/forward_params.h"
#include "xllm/proto/model_execution.pb.h"

namespace xllm_omni {
namespace {
class ScopedContiguousInputBuffer final {
 public:
  explicit ScopedContiguousInputBuffer(bool enabled)
      : previous_enabled_(xllm::ExecutionConfig::get_instance()
                              .use_contiguous_input_buffer()) {
    xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer(enabled);
  }

  ~ScopedContiguousInputBuffer() {
    xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer(
        previous_enabled_);
  }

 private:
  bool previous_enabled_;
};
void expect_dit_forward_input_eq(const DiTForwardInput& actual,
                                 const DiTForwardInput& expected) {
  EXPECT_EQ(actual.model_params.batch_size, expected.model_params.batch_size);
  EXPECT_EQ(actual.model_params.prompts, expected.model_params.prompts);
  EXPECT_EQ(actual.model_params.prompts_2, expected.model_params.prompts_2);
  EXPECT_EQ(actual.model_params.negative_prompts,
            expected.model_params.negative_prompts);
  EXPECT_EQ(actual.model_params.negative_prompts_2,
            expected.model_params.negative_prompts_2);
  EXPECT_EQ(actual.model_params.generation_params,
            expected.model_params.generation_params);

  ASSERT_EQ(actual.model_params.media_sources.size(),
            expected.model_params.media_sources.size());
  for (size_t index = 0; index < expected.model_params.media_sources.size();
       ++index) {
    const MediaNamedTensor& actual_source =
        actual.model_params.media_sources.at(index);
    const MediaNamedTensor& expected_source =
        expected.model_params.media_sources.at(index);
    EXPECT_EQ(actual_source.name, expected_source.name);
    EXPECT_EQ(actual_source.modality, expected_source.modality);
    EXPECT_TRUE(actual_source.tensor.device().is_cpu());
    EXPECT_EQ(actual_source.tensor.scalar_type(),
              expected_source.tensor.scalar_type());
    EXPECT_TRUE(torch::equal(actual_source.tensor, expected_source.tensor));
  }

  ASSERT_EQ(actual.model_params.tensor_sources.size(),
            expected.model_params.tensor_sources.size());
  for (size_t index = 0; index < expected.model_params.tensor_sources.size();
       ++index) {
    const NamedTensor& actual_source =
        actual.model_params.tensor_sources.entries()[index];
    const NamedTensor& expected_source =
        expected.model_params.tensor_sources.entries()[index];
    EXPECT_EQ(actual_source.name, expected_source.name);
    EXPECT_TRUE(actual_source.tensor.device().is_cpu());
    EXPECT_EQ(actual_source.tensor.scalar_type(),
              expected_source.tensor.scalar_type());
    EXPECT_TRUE(torch::equal(actual_source.tensor, expected_source.tensor));
  }
}

void overwrite_packed_uint64(std::string& payload,
                             size_t offset,
                             uint64_t value) {
  for (size_t index = 0; index < sizeof(value); ++index) {
    payload.at(offset + index) =
        static_cast<char>((value >> (index * 8)) & 0xff);
  }
}
uint64_t read_packed_uint64(const std::string& payload, size_t offset) {
  uint64_t value = 0;
  for (size_t index = 0; index < sizeof(value); ++index) {
    value |=
        static_cast<uint64_t>(static_cast<uint8_t>(payload.at(offset + index)))
        << (index * 8);
  }
  return value;
}
TEST(SharedMemoryShutdownTest, CancellationDoesNotPublishOrConsumeInput) {
  ScopedContiguousInputBuffer contiguous_input_buffer(/*enabled=*/false);
  const std::string name = "shm_input_local_stop_" + std::to_string(getpid());
  bool is_creator = false;
  xllm::SharedMemoryTransport writer(
      name, /*size=*/1 << 20, is_creator, xllm::ForwardType::RAW_INPUT);
  xllm::SharedMemoryTransport stopped_reader(
      name, /*size=*/1 << 20, is_creator, xllm::ForwardType::RAW_INPUT);
  xllm::SharedMemoryTransport active_reader(
      name, /*size=*/1 << 20, is_creator, xllm::ForwardType::RAW_INPUT);
  stopped_reader.stop_input_read();
  DiTForwardInput source;
  source.model_params.batch_size = 1;
  source.model_params.prompts = {
      "Keep the pending request for active readers."};
  ASSERT_TRUE(DiTSharedMemoryTransport(writer).input_write(source));
  DiTForwardInput cancelled;
  cancelled.model_params.batch_size = 7;
  EXPECT_FALSE(DiTSharedMemoryTransport(stopped_reader).input_read(cancelled));
  EXPECT_EQ(cancelled.model_params.batch_size, 7);
  DiTForwardInput received;
  ASSERT_TRUE(DiTSharedMemoryTransport(active_reader).input_read(received));
  EXPECT_EQ(received.model_params.batch_size, source.model_params.batch_size);
  EXPECT_EQ(received.model_params.prompts, source.model_params.prompts);
}

TEST(DiTPackedInputTest, NativeDiTPackedProtoRejectsMalformedPayloads) {
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.prompts = {"prompt"};
  input.model_params.tensor_sources.add("latent", torch::tensor({1.5f, 2.5f}));
  xllm::proto::PackedForwardInput packed_input;
  ASSERT_TRUE(input.to_packed_proto(&packed_input));
  DiTForwardInput baseline;
  ASSERT_TRUE(baseline.from_packed_proto(packed_input));
  ASSERT_GT(packed_input.payload().size(), 40u);
  const uint64_t descriptor_bytes =
      read_packed_uint64(packed_input.payload(), /*offset=*/16);
  const uint64_t arena_offset =
      read_packed_uint64(packed_input.payload(), /*offset=*/24);
  const uint64_t arena_bytes =
      read_packed_uint64(packed_input.payload(), /*offset=*/32);

  std::vector<std::pair<std::string, std::string>> malformed_payloads;
  malformed_payloads.reserve(15);
  malformed_payloads.emplace_back("empty", "");
  malformed_payloads.emplace_back("truncated header",
                                  packed_input.payload().substr(0, 39));
  malformed_payloads.emplace_back("unknown version", packed_input.payload());
  malformed_payloads.back().second[8] = 127;
  malformed_payloads.emplace_back("zero domain", packed_input.payload());
  malformed_payloads.back().second[10] = 0;
  malformed_payloads.emplace_back("token domain", packed_input.payload());
  malformed_payloads.back().second[10] = 1;
  malformed_payloads.emplace_back("VLM domain", packed_input.payload());
  malformed_payloads.back().second[10] = 2;
  malformed_payloads.emplace_back("unsupported domain", packed_input.payload());
  malformed_payloads.back().second[10] = 3;
  malformed_payloads.emplace_back("unknown domain", packed_input.payload());
  malformed_payloads.back().second[10] = 127;
  malformed_payloads.emplace_back("overlapping arena", packed_input.payload());
  overwrite_packed_uint64(malformed_payloads.back().second,
                          /*offset=*/24,
                          /*value=*/0);
  malformed_payloads.emplace_back("arena beyond payload",
                                  packed_input.payload());
  overwrite_packed_uint64(
      malformed_payloads.back().second,
      /*offset=*/24,
      static_cast<uint64_t>(packed_input.payload().size()) + 16);
  malformed_payloads.emplace_back("overflowing descriptor",
                                  packed_input.payload());
  overwrite_packed_uint64(malformed_payloads.back().second,
                          /*offset=*/16,
                          std::numeric_limits<uint64_t>::max());
  malformed_payloads.emplace_back("missing static step mask",
                                  packed_input.payload());
  overwrite_packed_uint64(malformed_payloads.back().second,
                          /*offset=*/16,
                          descriptor_bytes - sizeof(uint64_t));
  malformed_payloads.emplace_back(
      "truncated arena",
      packed_input.payload().substr(0, packed_input.payload().size() - 1));
  malformed_payloads.emplace_back("unconsumed descriptor byte",
                                  packed_input.payload());
  malformed_payloads.back().second.insert(
      static_cast<size_t>(40 + descriptor_bytes), /*count=*/16, /*ch=*/'\0');
  overwrite_packed_uint64(malformed_payloads.back().second,
                          /*offset=*/16,
                          descriptor_bytes + 1);
  overwrite_packed_uint64(malformed_payloads.back().second,
                          /*offset=*/24,
                          arena_offset + 16);
  malformed_payloads.emplace_back("unconsumed arena byte",
                                  packed_input.payload());
  malformed_payloads.back().second += '\0';
  overwrite_packed_uint64(malformed_payloads.back().second,
                          /*offset=*/32,
                          arena_bytes + 1);

  for (const auto& [name, payload] : malformed_payloads) {
    SCOPED_TRACE(name);
    xllm::proto::PackedForwardInput malformed_input;
    malformed_input.set_payload(payload);
    DiTForwardInput unpacked_input;
    EXPECT_FALSE(unpacked_input.from_packed_proto(malformed_input));
  }
}

TEST(DiTPackedInputTest, PackedTokenDecoderRejectsNativeDiTDomain) {
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.prompts = {"prompt"};
  input.model_params.tensor_sources.add("latent", torch::tensor({1.5f, 2.5f}));
  xllm::proto::PackedForwardInput packed_input;
  ASSERT_TRUE(input.to_packed_proto(&packed_input));

  xllm::ForwardInput token_input;
  EXPECT_FALSE(token_input.from_packed_proto(packed_input));
  EXPECT_FALSE(token_input.runtime.input_host_buffer.defined());
}

TEST(DiTPackedInputTest,
     NativeDiTPackedProtoPreservesInputsAndGenerationParams) {
  DiTForwardInput dit_input;
  dit_input.model_params.batch_size = 2;
  dit_input.model_params.prompts = {"first prompt", "second prompt"};
  dit_input.model_params.prompts_2 = {"first detail", "second detail"};
  dit_input.model_params.negative_prompts = {"first exclusion",
                                             "second exclusion"};
  dit_input.model_params.negative_prompts_2 = {"first negative detail",
                                               "second negative detail"};
  dit_input.model_params.media_sources.add(
      "unknown", "image", torch::tensor({1, 2}, torch::dtype(torch::kUInt8)));
  dit_input.model_params.media_sources.add(
      "unknown", "image", torch::tensor({3, 4}, torch::dtype(torch::kUInt8)));
  dit_input.model_params.media_sources.add(
      "mask_image",
      "image",
      torch::tensor({5, 6}, torch::dtype(torch::kUInt8)));
  dit_input.model_params.media_sources.add(
      "prompt_audio", "audio", torch::tensor({0.25f, 0.5f}));
  dit_input.model_params.tensor_sources.add("prompt_embed",
                                            torch::tensor({1.5f, 2.5f}));
  dit_input.model_params.tensor_sources.add("latent",
                                            torch::tensor({3.5f, 4.5f}));
  DiTGenerationParams& params = dit_input.model_params.generation_params;
  params.width = 640;
  params.height = 480;
  params.num_inference_steps = 31;
  params.true_cfg_scale = 2.5f;
  params.guidance_scale = 6.5f;
  params.num_images_per_prompt = 2;
  params.num_videos_per_prompt = 3;
  params.seed = 1234567;
  params.seed_is_set = true;
  params.max_sequence_length = 768;
  params.strength = 0.75f;
  params.audio_sampling_rate = 48000;
  params.num_frames = 49;
  params.video_fps = 12.5;
  params.guidance_scale_2 = 4.25f;
  params.seconds = 7;
  params.boundary_ratio = 0.8f;
  params.flow_shift = 1.25f;

  xllm::proto::PackedForwardInput packed_input;
  ASSERT_TRUE(dit_input.to_packed_proto(&packed_input));
  ASSERT_GE(packed_input.payload().size(), 40u);
  EXPECT_EQ(static_cast<uint8_t>(packed_input.payload()[10]), 4u);

  DiTForwardInput unpacked_input;
  ASSERT_TRUE(unpacked_input.from_packed_proto(packed_input));
  expect_dit_forward_input_eq(unpacked_input, dit_input);

  xllm::proto::DiTForwardInput proto_input;
  ASSERT_TRUE(dit_input.to_proto(&proto_input));
  DiTForwardInput proto_input_round_trip;
  ASSERT_TRUE(proto_input_round_trip.from_proto(proto_input));
  expect_dit_forward_input_eq(proto_input_round_trip, dit_input);

  xllm::proto::DiTGenerationParams proto_params;
  ASSERT_TRUE(params.to_proto(&proto_params));
  DiTGenerationParams proto_round_trip;
  ASSERT_TRUE(proto_round_trip.from_proto(proto_params));
  EXPECT_EQ(proto_round_trip, params);
}

TEST(DiTPackedInputTest, NativeDiTPackedProtoOwnsSourcesAfterPayloadRelease) {
  DiTForwardInput unpacked_input;
  {
    DiTForwardInput source;
    source.model_params.batch_size = 1;
    source.model_params.prompts = {"retained prompt"};
    source.model_params.media_sources.add(
        "image", "image", torch::tensor({1, 2}, torch::dtype(torch::kUInt8)));
    source.model_params.media_sources.add(
        "prompt_audio", "audio", torch::tensor({0.25f, 0.5f}));
    source.model_params.tensor_sources.add("latent",
                                           torch::tensor({1.5f, 2.5f}));
    source.model_params.tensor_sources.add(
        "empty", torch::empty({0, 2}, torch::dtype(torch::kFloat32)));
    xllm::proto::PackedForwardInput packed_input;
    ASSERT_TRUE(source.to_packed_proto(&packed_input));
    ASSERT_TRUE(unpacked_input.from_packed_proto(packed_input));
    packed_input.mutable_payload()->assign(packed_input.payload().size(), '\0');
  }

  EXPECT_EQ(unpacked_input.model_params.prompts,
            std::vector<std::string>({"retained prompt"}));
  ASSERT_EQ(unpacked_input.model_params.media_sources.size(), 2u);
  EXPECT_TRUE(
      torch::equal(unpacked_input.model_params.media_sources.at(0).tensor,
                   torch::tensor({1, 2}, torch::dtype(torch::kUInt8))));
  EXPECT_TRUE(
      torch::equal(unpacked_input.model_params.media_sources.at(1).tensor,
                   torch::tensor({0.25f, 0.5f})));
  ASSERT_EQ(unpacked_input.model_params.tensor_sources.size(), 2u);
  EXPECT_TRUE(torch::equal(
      unpacked_input.model_params.tensor_sources.entries()[0].tensor,
      torch::tensor({1.5f, 2.5f})));
  EXPECT_TRUE(
      unpacked_input.model_params.tensor_sources.entries()[1].tensor.defined());
  EXPECT_EQ(unpacked_input.model_params.tensor_sources.entries()[1]
                .tensor.sizes()
                .vec(),
            std::vector<int64_t>({0, 2}));

  const DiTModelParams prepared_input =
      unpacked_input.model_params.to(torch::Device(torch::kCPU));
  EXPECT_EQ(prepared_input.media_sources.at(0).tensor.scalar_type(),
            torch::kUInt8);
  EXPECT_EQ(prepared_input.media_sources.at(1).tensor.scalar_type(),
            torch::kFloat32);
  EXPECT_EQ(prepared_input.tensor_sources.entries()[0].tensor.scalar_type(),
            torch::kBFloat16);
  EXPECT_EQ(prepared_input.tensor_sources.entries()[1].tensor.scalar_type(),
            torch::kBFloat16);
  EXPECT_TRUE(torch::equal(prepared_input.tensor_sources.entries()[0].tensor,
                           torch::tensor({1.5f, 2.5f}, torch::kBFloat16)));
  EXPECT_TRUE(torch::equal(prepared_input.media_sources.at(1).tensor,
                           torch::tensor({0.25f, 0.5f})));
}

TEST(DiTPackedInputTest,
     DiTModelParamsConversionRetainsInputsAfterSourceRelease) {
  const xllm::TensorParameters image_parameters = {{"frame_count", int64_t{2}}};
  const xllm::TensorParameters latent_parameters = {
      {"layout", std::string("BCHW")}};
  DiTModelParams prepared;
  {
    DiTModelParams source;
    source.batch_size = 1;
    source.prompts = {"prompt"};
    source.prompts_2 = {"detail"};
    source.negative_prompts = {"exclusion"};
    source.negative_prompts_2 = {"negative detail"};
    source.generation_params.width = 640;
    source.generation_params.seed = 0;
    source.generation_params.seed_is_set = true;
    source.media_sources.add("image",
                             "image",
                             torch::tensor({1, 2}, torch::kUInt8),
                             image_parameters);
    source.media_sources.add(
        "prompt_audio", "audio", torch::tensor({0.25f, 0.5f}));
    source.tensor_sources.add(
        "latent", torch::tensor({1.5f, 2.5f}), latent_parameters);

    prepared = source.to(torch::Device(torch::kCPU), torch::kBFloat16);
    ASSERT_EQ(prepared.tensor_sources.size(), 1u);
    ASSERT_EQ(prepared.media_sources.size(), 2u);
    EXPECT_EQ(source.tensor_sources.entries()[0].tensor.scalar_type(),
              torch::kFloat32);
    EXPECT_NE(prepared.tensor_sources.entries()[0].tensor.data_ptr(),
              source.tensor_sources.entries()[0].tensor.data_ptr());
    EXPECT_EQ(prepared.media_sources.at(0).tensor.data_ptr(),
              source.media_sources.at(0).tensor.data_ptr());
    source.prompts[0] = "changed prompt";
    source.generation_params.width = 128;
  }

  EXPECT_EQ(prepared.batch_size, 1);
  EXPECT_EQ(prepared.prompts, std::vector<std::string>{"prompt"});
  EXPECT_EQ(prepared.prompts_2, std::vector<std::string>{"detail"});
  EXPECT_EQ(prepared.negative_prompts, std::vector<std::string>{"exclusion"});
  EXPECT_EQ(prepared.negative_prompts_2,
            std::vector<std::string>{"negative detail"});
  EXPECT_EQ(prepared.generation_params.width, 640);
  EXPECT_EQ(prepared.generation_params.seed, 0);
  EXPECT_TRUE(prepared.generation_params.seed_is_set);
  ASSERT_EQ(prepared.media_sources.size(), 2u);
  EXPECT_EQ(prepared.media_sources.at(0).name, "image");
  EXPECT_EQ(prepared.media_sources.at(0).modality, "image");
  EXPECT_EQ(prepared.media_sources.at(0).parameters, image_parameters);
  EXPECT_TRUE(torch::equal(prepared.media_sources.at(0).tensor,
                           torch::tensor({1, 2}, torch::kUInt8)));
  EXPECT_TRUE(torch::equal(prepared.media_sources.at(1).tensor,
                           torch::tensor({0.25f, 0.5f})));
  ASSERT_EQ(prepared.tensor_sources.size(), 1u);
  EXPECT_EQ(prepared.tensor_sources.entries()[0].name, "latent");
  EXPECT_EQ(prepared.tensor_sources.entries()[0].parameters, latent_parameters);
  EXPECT_TRUE(torch::equal(prepared.tensor_sources.entries()[0].tensor,
                           torch::tensor({1.5f, 2.5f}, torch::kBFloat16)));
}

TEST(DiTPackedInputTest, NativeDiTPackedProtoRoundTripsEmptyInput) {
  DiTForwardInput input;
  xllm::proto::PackedForwardInput packed_input;
  ASSERT_TRUE(input.to_packed_proto(&packed_input));

  DiTForwardInput unpacked_input;
  ASSERT_TRUE(unpacked_input.from_packed_proto(packed_input));
  expect_dit_forward_input_eq(unpacked_input, input);
}

TEST(DiTPackedInputTest,
     NativeDiTShmRoundTripOwnsTensorSourcesAcrossSegmentOverwrite) {
  DiTForwardInput input;
  input.model_params.batch_size = 2;
  input.model_params.prompts = {"first prompt", "second prompt"};
  input.model_params.prompts_2 = {"first detail", "second detail"};
  input.model_params.negative_prompts = {"first exclusion", "second exclusion"};
  input.model_params.negative_prompts_2 = {"first negative detail",
                                           "second negative detail"};
  input.model_params.generation_params.width = 640;
  input.model_params.generation_params.height = 480;
  input.model_params.generation_params.seed = 1234567;
  input.model_params.generation_params.seed_is_set = true;
  input.model_params.generation_params.audio_sampling_rate = 48000;
  input.model_params.tensor_sources.add("latent", torch::tensor({1.5f, 2.5f}));
  input.model_params.tensor_sources.add("prompt_embed",
                                        torch::tensor({3.5f, 4.5f}));
  input.model_params.media_sources.add(
      "prompt_audio", "audio", torch::tensor({0.25f, 0.5f}));

  DiTForwardInput round_trip;
  {
    const std::string shm_name =
        xllm::SharedMemoryTransport::create_unique_name(
            "batch_test_native_dit",
            /*dp_group=*/0,
            xllm::ForwardType::RAW_INPUT,
            /*rank=*/0);
    bool is_creator = false;
    xllm::SharedMemoryTransport writer_manager(shm_name,
                                               /*size=*/1 << 20,
                                               is_creator,
                                               xllm::ForwardType::RAW_INPUT);
    bool is_reader_creator = false;
    xllm::SharedMemoryTransport reader_manager(shm_name,
                                               /*size=*/1 << 20,
                                               is_reader_creator,
                                               xllm::ForwardType::RAW_INPUT);
    ASSERT_TRUE(DiTSharedMemoryTransport(writer_manager).input_write(input));
    ASSERT_TRUE(
        DiTSharedMemoryTransport(reader_manager).input_read(round_trip));

    DiTForwardInput overwrite_input = input;
    overwrite_input.model_params.batch_size = 9;
    for (NamedTensor& source :
         overwrite_input.model_params.tensor_sources.entries()) {
      source.tensor = torch::zeros_like(source.tensor);
    }
    for (MediaNamedTensor& source :
         overwrite_input.model_params.media_sources.entries()) {
      source.tensor = torch::zeros_like(source.tensor);
    }
    ASSERT_TRUE(
        DiTSharedMemoryTransport(writer_manager).input_write(overwrite_input));

    DiTForwardInput overwritten_round_trip;
    ASSERT_TRUE(DiTSharedMemoryTransport(reader_manager)
                    .input_read(overwritten_round_trip));
    EXPECT_EQ(overwritten_round_trip.model_params.batch_size, 9);
    ASSERT_EQ(overwritten_round_trip.model_params.media_sources.size(), 1u);
    EXPECT_TRUE(torch::equal(
        overwritten_round_trip.model_params.media_sources.entries()[0].tensor,
        torch::zeros({2}, torch::dtype(torch::kFloat32))));
  }

  EXPECT_EQ(round_trip.model_params.batch_size, input.model_params.batch_size);
  EXPECT_EQ(round_trip.model_params.prompts, input.model_params.prompts);
  EXPECT_EQ(round_trip.model_params.prompts_2, input.model_params.prompts_2);
  EXPECT_EQ(round_trip.model_params.negative_prompts,
            input.model_params.negative_prompts);
  EXPECT_EQ(round_trip.model_params.negative_prompts_2,
            input.model_params.negative_prompts_2);
  EXPECT_EQ(round_trip.model_params.generation_params,
            input.model_params.generation_params);

  ASSERT_EQ(round_trip.model_params.media_sources.size(),
            input.model_params.media_sources.size());
  for (size_t index = 0; index < input.model_params.media_sources.size();
       ++index) {
    const MediaNamedTensor& actual_source =
        round_trip.model_params.media_sources.at(index);
    const MediaNamedTensor& expected_source =
        input.model_params.media_sources.at(index);
    EXPECT_EQ(actual_source.name, expected_source.name);
    EXPECT_EQ(actual_source.modality, expected_source.modality);
    EXPECT_EQ(actual_source.tensor.scalar_type(), torch::kFloat32);
    EXPECT_TRUE(actual_source.tensor.device().is_cpu());
    EXPECT_TRUE(torch::equal(actual_source.tensor, expected_source.tensor));
  }

  ASSERT_EQ(round_trip.model_params.tensor_sources.size(),
            input.model_params.tensor_sources.size());
  for (size_t index = 0; index < input.model_params.tensor_sources.size();
       ++index) {
    const NamedTensor& actual_source =
        round_trip.model_params.tensor_sources.entries()[index];
    const NamedTensor& expected_source =
        input.model_params.tensor_sources.entries()[index];
    EXPECT_EQ(actual_source.name, expected_source.name);
    EXPECT_EQ(actual_source.tensor.scalar_type(), torch::kFloat32);
    EXPECT_TRUE(actual_source.tensor.device().is_cpu());
    EXPECT_TRUE(torch::equal(actual_source.tensor, expected_source.tensor));
  }

  const DiTModelParams prepared_input =
      round_trip.model_params.to(torch::Device(torch::kCPU));
  EXPECT_EQ(prepared_input.tensor_sources.entries()[0].tensor.scalar_type(),
            torch::kBFloat16);
  EXPECT_EQ(prepared_input.media_sources.entries()[0].tensor.scalar_type(),
            torch::kFloat32);
}

TEST(DiTPackedInputTest, RejectsLanguageAndVisionPayloads) {
  for (bool multimodal : {false, true}) {
    xllm::ForwardInput source(multimodal);
    xllm::proto::PackedForwardInput payload;
    ASSERT_TRUE(source.to_packed_proto(&payload));
    DiTForwardInput input;
    EXPECT_FALSE(input.from_packed_proto(payload));
  }
}

TEST(DiTPackedInputTest, PreservesSharedEncoderStagesAndControlId) {
  for (auto stage :
       {DiTModelParams::Stage::ENCODE, DiTModelParams::Stage::RELEASE}) {
    DiTForwardInput source;
    source.model_params.stage = stage;
    source.model_params.batch_size = 1;
    source.model_params.conditioning_request_ids = {"video-42"};
    source.model_params.generation_params.control_id = 37;
    xllm::proto::PackedForwardInput payload;
    ASSERT_TRUE(source.to_packed_proto(&payload));
    DiTForwardInput restored;
    ASSERT_TRUE(restored.from_packed_proto(payload));
    EXPECT_EQ(restored.model_params.stage, stage);
    EXPECT_EQ(restored.model_params.conditioning_request_ids,
              source.model_params.conditioning_request_ids);
    EXPECT_EQ(restored.model_params.generation_params.control_id, 37);
    payload.mutable_payload()->at(8) = 30;
    EXPECT_FALSE(restored.from_packed_proto(payload));
  }
}

}  // namespace
}  // namespace xllm_omni
