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

#include "core/framework/config/execution_config.h"
#include "core/runtime/forward_params.h"
#include "worker.pb.h"
#include "xllm-diffusion/transport/dit_shared_memory_transport.h"
namespace xllm {
namespace {
class ScopedContiguousInputBuffer final {
 public:
  explicit ScopedContiguousInputBuffer(bool enabled)
      : previous_enabled_(
            ExecutionConfig::get_instance().use_contiguous_input_buffer()) {
    ExecutionConfig::get_instance().use_contiguous_input_buffer(enabled);
  }

  ~ScopedContiguousInputBuffer() {
    ExecutionConfig::get_instance().use_contiguous_input_buffer(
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
  EXPECT_EQ(actual.model_params.audio_prompt_text,
            expected.model_params.audio_prompt_text);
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
    EXPECT_EQ(actual_source.parameters, expected_source.parameters);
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
    EXPECT_EQ(actual_source.parameters, expected_source.parameters);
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
  SharedMemoryTransport writer(
      name, /*size=*/1 << 20, is_creator, ForwardType::RAW_INPUT);
  SharedMemoryTransport stopped_reader(
      name, /*size=*/1 << 20, is_creator, ForwardType::RAW_INPUT);
  SharedMemoryTransport active_reader(
      name, /*size=*/1 << 20, is_creator, ForwardType::RAW_INPUT);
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

TEST(BatchPackedInputTest, NativeDiTPackedProtoRejectsMalformedPayloads) {
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.prompts = {"prompt"};
  const std::string key = "latent_dimensions";
  input.model_params.tensor_sources.add(
      "latent", torch::tensor({1.5f, 2.5f}), {{key, std::vector<int64_t>{2}}});
  proto::PackedForwardInput packed_input;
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
  const size_t key_offset = packed_input.payload().find(key);
  ASSERT_NE(key_offset, std::string::npos);
  const size_t tag_offset = key_offset + key.size();
  malformed_payloads.emplace_back("invalid parameter tag",
                                  packed_input.payload());
  malformed_payloads.back().second[tag_offset] = 127;
  malformed_payloads.emplace_back("invalid parameter length",
                                  packed_input.payload());
  overwrite_packed_uint64(malformed_payloads.back().second,
                          tag_offset + sizeof(uint8_t),
                          std::numeric_limits<uint64_t>::max());
  // The final fields in v17 are the TaylorSeer flag and its int32 order.
  malformed_payloads.emplace_back("invalid generation flag",
                                  packed_input.payload());
  malformed_payloads.back()
      .second[40 + descriptor_bytes - sizeof(int32_t) - 1] = 2;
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
    proto::PackedForwardInput malformed_input;
    malformed_input.set_payload(payload);
    DiTForwardInput unpacked_input;
    unpacked_input.model_params.prompts = {"unchanged"};
    EXPECT_FALSE(unpacked_input.from_packed_proto(malformed_input));
    EXPECT_EQ(unpacked_input.model_params.prompts,
              std::vector<std::string>{"unchanged"});
    EXPECT_EQ(unpacked_input.model_params.tensor_sources.size(), 0u);
  }
}

TEST(BatchPackedInputTest, PackedTokenDecoderRejectsNativeDiTDomain) {
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.prompts = {"prompt"};
  input.model_params.tensor_sources.add("latent", torch::tensor({1.5f, 2.5f}));
  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(input.to_packed_proto(&packed_input));

  ForwardInput token_input;
  EXPECT_FALSE(token_input.from_packed_proto(packed_input));
  EXPECT_FALSE(token_input.runtime.input_host_buffer.defined());
}

TEST(BatchPackedInputTest,
     NativeDiTPackedProtoPreservesInputsAndGenerationParams) {
  DiTForwardInput dit_input;
  dit_input.model_params.batch_size = 2;
  dit_input.model_params.prompts = {"first prompt", "second prompt"};
  dit_input.model_params.prompts_2 = {"first detail", "second detail"};
  dit_input.model_params.negative_prompts = {"first exclusion",
                                             "second exclusion"};
  dit_input.model_params.negative_prompts_2 = {"first negative detail",
                                               "second negative detail"};
  dit_input.model_params.audio_prompt_text = "spoken prompt transcript";
  dit_input.model_params.media_sources.add(
      "unknown", "image", torch::tensor({1, 2}, torch::dtype(torch::kUInt8)));
  dit_input.model_params.media_sources.add(
      "unknown", "image", torch::tensor({3, 4}, torch::dtype(torch::kUInt8)));
  dit_input.model_params.media_sources.add(
      "mask_image",
      "image",
      torch::tensor({5, 6}, torch::dtype(torch::kUInt8)));
  dit_input.model_params.media_sources.add(
      "prompt_audio",
      "audio",
      torch::tensor({0.25f, 0.5f}),
      {{"normalized", true}, {"sample_rate", int64_t{48000}}, {"gain", 0.25}});
  dit_input.model_params.tensor_sources.add("prompt_embed",
                                            torch::tensor({1.5f, 2.5f}));
  dit_input.model_params.tensor_sources.add(
      "latent",
      torch::tensor({3.5f, 4.5f}),
      {{"layout", std::string("BC")},
       {"seed", std::numeric_limits<uint64_t>::max()},
       {"shape", std::vector<int64_t>{1, 2}}});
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
  params.enable_cfg_renorm = false;
  params.cfg_renorm_min = 0.25f;
  params.audio_duration_frames = 321;
  params.audio_steps = 24;
  params.audio_guidance_method = "apg";
  params.audio_sampling_rate = 48000;
  params.num_frames = 49;
  params.video_fps = 12.5;
  params.guidance_scale_2 = 4.25f;
  params.seconds = 7;
  params.boundary_ratio = 0.8f;
  params.flow_shift = 1.25f;

  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(dit_input.to_packed_proto(&packed_input));
  ASSERT_GE(packed_input.payload().size(), 40u);
  EXPECT_EQ(static_cast<uint8_t>(packed_input.payload()[10]), 4u);

  DiTForwardInput unpacked_input;
  ASSERT_TRUE(unpacked_input.from_packed_proto(packed_input));
  expect_dit_forward_input_eq(unpacked_input, dit_input);

  proto::DiTForwardInput proto_input;
  ASSERT_TRUE(dit_input.to_proto(&proto_input));
  DiTForwardInput proto_input_round_trip;
  ASSERT_TRUE(proto_input_round_trip.from_proto(proto_input));
  expect_dit_forward_input_eq(proto_input_round_trip, dit_input);

  proto::DiTGenerationParams proto_params;
  ASSERT_TRUE(params.to_proto(&proto_params));
  DiTGenerationParams proto_round_trip;
  ASSERT_TRUE(proto_round_trip.from_proto(proto_params));
  EXPECT_EQ(proto_round_trip, params);
}

TEST(BatchPackedInputTest, NativeDiTPackedProtoOwnsSourcesAfterPayloadRelease) {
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
    proto::PackedForwardInput packed_input;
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

TEST(BatchPackedInputTest,
     DiTModelParamsConversionRetainsInputsAfterSourceRelease) {
  const TensorParameters image_parameters = {{"frame_count", int64_t{2}}};
  const TensorParameters latent_parameters = {{"layout", std::string("BCHW")}};
  DiTModelParams prepared;
  {
    DiTModelParams source;
    source.batch_size = 1;
    source.prompts = {"prompt"};
    source.prompts_2 = {"detail"};
    source.negative_prompts = {"exclusion"};
    source.negative_prompts_2 = {"negative detail"};
    source.audio_prompt_text = "spoken transcript";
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
  EXPECT_EQ(prepared.audio_prompt_text, "spoken transcript");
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

TEST(BatchPackedInputTest, NativeDiTPackedProtoRoundTripsEmptyInput) {
  DiTForwardInput input;
  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(input.to_packed_proto(&packed_input));

  DiTForwardInput unpacked_input;
  ASSERT_TRUE(unpacked_input.from_packed_proto(packed_input));
  expect_dit_forward_input_eq(unpacked_input, input);
}

}  // namespace
}  // namespace xllm
