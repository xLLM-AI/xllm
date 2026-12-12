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

#include "worker.pb.h"
#include "xllm-diffusion/distributed_runtime/dit_worker_model_codec.h"
#include "xllm-diffusion/runtime/dit_forward_params.h"
namespace xllm {
namespace {
DiTForwardOutput original_dit_output() {
  DiTForwardOutput output;
  output.tensors = {torch::tensor({19.0f})};
  output.audio_tensors = {torch::tensor({0.75f, 1.0f})};
  return output;
}

void expect_original_dit_output(const DiTForwardOutput& output) {
  ASSERT_EQ(output.tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.tensors[0], torch::tensor({19.0f})));
  ASSERT_EQ(output.audio_tensors.size(), 1);
  EXPECT_TRUE(
      torch::equal(output.audio_tensors[0], torch::tensor({0.75f, 1.0f})));
}

TEST(DiTProtocolTest, GenerationParamsEncodeReuseClearsUnsetOptionals) {
  DiTGenerationParams source;
  source.seed = 42;
  source.seed_is_set = true;
  proto::DiTGenerationParams encoded;
  ASSERT_TRUE(source.to_proto(&encoded));
  ASSERT_TRUE(encoded.has_seed());

  source.seed_is_set = false;
  ASSERT_TRUE(source.to_proto(&encoded));
  EXPECT_FALSE(encoded.has_seed());
  EXPECT_FALSE(encoded.seed_is_set());
}

TEST(DiTProtocolTest, GenerationParamsDecodeReuseRestoresOptionalDefaults) {
  proto::DiTGenerationParams source;
  source.set_seed(42);
  source.set_seed_is_set(true);
  source.set_audio_duration_frames(8);
  source.set_audio_steps(6);
  source.set_audio_guidance_method("test");
  source.set_audio_sampling_rate(1234);
  DiTGenerationParams decoded;
  ASSERT_TRUE(decoded.from_proto(source));
  ASSERT_EQ(decoded.seed, 42);
  ASSERT_EQ(decoded.audio_steps, 6);

  source.Clear();
  ASSERT_TRUE(decoded.from_proto(source));
  const DiTGenerationParams defaults;
  EXPECT_FALSE(decoded.seed_is_set);
  EXPECT_EQ(decoded.seed, defaults.seed);
  EXPECT_EQ(decoded.audio_duration_frames, defaults.audio_duration_frames);
  EXPECT_EQ(decoded.audio_steps, defaults.audio_steps);
  EXPECT_EQ(decoded.audio_guidance_method, defaults.audio_guidance_method);
  EXPECT_EQ(decoded.audio_sampling_rate, defaults.audio_sampling_rate);
}

TEST(DiTProtocolTest, GenerationParamsAcceptLegacyAndExplicitZeroSeed) {
  proto::DiTGenerationParams legacy;
  legacy.set_seed(42);
  ASSERT_FALSE(legacy.seed_is_set());
  DiTGenerationParams decoded;
  ASSERT_TRUE(decoded.from_proto(legacy));
  EXPECT_TRUE(decoded.seed_is_set);
  EXPECT_EQ(decoded.seed, 42);

  DiTGenerationParams explicit_zero;
  explicit_zero.seed_is_set = true;
  explicit_zero.seed = 0;
  proto::DiTGenerationParams encoded;
  ASSERT_TRUE(explicit_zero.to_proto(&encoded));
  ASSERT_TRUE(encoded.has_seed());
  EXPECT_EQ(encoded.seed(), 0);
  ASSERT_TRUE(decoded.from_proto(encoded));
  EXPECT_TRUE(decoded.seed_is_set);
  EXPECT_EQ(decoded.seed, 0);
}

TEST(DiTProtocolTest, CacheDiTResolvedParametersSurviveProtoRoundTrip) {
  DiTGenerationParams source;
  source.enable_cache_dit = true;
  source.cache_dit_params.fn_compute_blocks = 2;
  source.cache_dit_params.bn_compute_blocks = 1;
  source.cache_dit_params.max_warmup_steps = 0;
  source.cache_dit_params.residual_diff_threshold = 0.4;
  source.cache_dit_params.max_continuous_cached_steps = -1;
  source.cache_dit_params.enable_taylorseer = false;
  source.cache_dit_params.taylorseer_order = 2;
  proto::DiTGenerationParams encoded;
  ASSERT_TRUE(source.to_proto(&encoded));
  DiTGenerationParams decoded;
  ASSERT_TRUE(decoded.from_proto(encoded));
  EXPECT_EQ(source, decoded);
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.generation_params = source;
  proto::PackedForwardInput packed;
  ASSERT_TRUE(input.to_packed_proto(&packed));
  DiTForwardInput lazy;
  ASSERT_TRUE(lazy.from_packed_proto(packed));
  const DiTForwardInput restored = lazy.to(torch::Device(torch::kCPU));
  EXPECT_EQ(restored.model_params.generation_params, source);
  decoded.cache_dit_params.enable_taylorseer = true;
  EXPECT_NE(source, decoded);
  decoded = source;
  decoded.enable_cache_dit = false;
  EXPECT_NE(source, decoded);
}

TEST(DiTProtocolTest, TensorAndAudioResultsReplacePreviousPayloads) {
  DiTForwardOutput source;
  source.tensors = {torch::tensor({5.0f, 6.0f})};
  source.audio_tensors = {torch::tensor({{0.25f, 0.5f}, {0.75f, 1.0f}})};
  proto::DITForwardResponse encoded;
  ASSERT_TRUE(encode_dit_output(source, &encoded));
  DiTForwardOutput decoded = original_dit_output();
  ASSERT_TRUE(decode_dit_output(encoded, decoded));
  ASSERT_EQ(decoded.tensors.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.tensors[0], source.tensors[0]));
  ASSERT_EQ(decoded.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.audio_tensors[0], source.audio_tensors[0]));

  source.tensors.clear();
  ASSERT_TRUE(encode_dit_output(source, &encoded));
  ASSERT_TRUE(decode_dit_output(encoded, decoded));
  EXPECT_TRUE(decoded.tensors.empty());
  ASSERT_EQ(decoded.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.audio_tensors[0], source.audio_tensors[0]));

  ASSERT_TRUE(encode_dit_output(DiTForwardOutput{}, &encoded));
  ASSERT_TRUE(decode_dit_output(encoded, decoded));
  EXPECT_TRUE(decoded.tensors.empty());
  EXPECT_TRUE(decoded.audio_tensors.empty());
}

TEST(DiTProtocolTest, InvalidTensorEncodePreservesDestination) {
  proto::DITForwardResponse destination;
  destination.mutable_dit_forward_output()
      ->mutable_audio_tensors()
      ->add_tensors();
  const std::string original = destination.SerializeAsString();
  DiTForwardOutput source;
  source.tensors = {torch::Tensor()};
  EXPECT_FALSE(encode_dit_output(source, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
  source.tensors = {
      torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}}).transpose(0, 1)};
  EXPECT_FALSE(encode_dit_output(source, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
  EXPECT_FALSE(encode_dit_output(source, nullptr));
}

TEST(DiTProtocolTest, InvalidTensorDecodePreservesDestination) {
  proto::DITForwardResponse source;
  source.mutable_dit_forward_output()->mutable_tensors()->add_tensors();
  DiTForwardOutput destination = original_dit_output();
  EXPECT_FALSE(decode_dit_output(source, destination));
  expect_original_dit_output(destination);
}

TEST(DiTProtocolTest, InvalidAudioTensorEncodePreservesDestination) {
  DiTForwardOutput source;
  source.tensors = {torch::tensor({5.0f, 6.0f})};
  source.audio_tensors = {torch::tensor({0.25f, 0.5f})};
  proto::DITForwardResponse destination;
  ASSERT_TRUE(encode_dit_output(source, &destination));
  const std::string original = destination.SerializeAsString();

  source.audio_tensors = {torch::Tensor()};
  EXPECT_FALSE(encode_dit_output(source, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
  source.audio_tensors = {
      torch::tensor({{0.25f, 0.5f}, {0.75f, 1.0f}}).transpose(0, 1)};
  EXPECT_FALSE(encode_dit_output(source, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
}

TEST(DiTProtocolTest, InvalidAudioTensorDecodePreservesDestination) {
  DiTForwardOutput source;
  source.tensors = {torch::tensor({5.0f, 6.0f})};
  source.audio_tensors = {torch::tensor({0.25f, 0.5f})};
  proto::DITForwardResponse encoded;
  ASSERT_TRUE(encode_dit_output(source, &encoded));
  encoded.mutable_dit_forward_output()->mutable_audio_tensors()->add_tensors();

  DiTForwardOutput destination = original_dit_output();
  const torch::Tensor original_audio = torch::tensor({0.75f, 1.0f});
  destination.audio_tensors = {original_audio};
  EXPECT_FALSE(decode_dit_output(encoded, destination));
  expect_original_dit_output(destination);
  ASSERT_EQ(destination.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(destination.audio_tensors[0], original_audio));
}

}  // namespace
}  // namespace xllm
