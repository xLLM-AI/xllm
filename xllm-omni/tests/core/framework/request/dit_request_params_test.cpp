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

#include "xllm-omni/core/framework/request/dit_request_params.h"

#include <google/protobuf/util/json_util.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "butil/base64.h"
#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/proto/image_generation.pb.h"
#include "xllm-omni/proto/video_generation.pb.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/framework/config/load_config.h"
#include "xllm/core/framework/config/model_config.h"
#include "xllm/core/util/binary_payload.h"

namespace xllm_omni {
namespace {

constexpr char kTinyPngBase64[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVQIHWP4z8AAAAMB"
    "AQBb2/lEAAAAAElFTkSuQmCC";

const std::string& TinyPngBytes() {
  static const std::string bytes = [] {
    std::string result;
    CHECK(butil::Base64Decode(kTinyPngBase64, &result));
    return result;
  }();
  return bytes;
}

xllm::proto::ImageGenerationRequest MakeImageRequest() {
  xllm::proto::ImageGenerationRequest request;
  request.set_model("QwenImageEditPlus");
  request.mutable_input()->set_prompt("edit image");
  return request;
}

xllm::proto::VideoGenerationRequest MakeVideoRequest() {
  xllm::proto::VideoGenerationRequest request;
  request.set_model("WanI2V");
  request.mutable_input()->set_prompt("animate image");
  return request;
}

TEST(DiTRequestParamsTest, RejectsNegativeImageCountBeforeBatching) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  request.mutable_parameters()->set_num_images_per_prompt(-1);
  const DiTRequestParams params(request, /*x_rid=*/"rid", /*x_rtime=*/"rtime");
  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, RejectsNonpositiveVideoCountsBeforeBatching) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  for (const int32_t count : {0, -1, std::numeric_limits<int32_t>::min()}) {
    SCOPED_TRACE(count);
    request.mutable_parameters()->set_num_videos_per_prompt(count);
    const DiTRequestParams params(
        request, /*x_rid=*/"rid", /*x_rtime=*/"rtime");
    EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
  }
}

TEST(DiTRequestParamsTest,
     ImageDefaultsRespectExplicitFieldsAndSkipVideoRules) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  request.set_model("MiniMax-H3-Image");
  DiTGenerationParams defaults;
  defaults.num_inference_steps = 6;
  defaults.guidance_scale = 1.0f;
  defaults.max_sequence_length = 4096;
  defaults.num_frames = 0;
  request.mutable_parameters()->set_size("1280*720");
  request.mutable_parameters()->set_seed(0);
  const DiTRequestParams image(request,
                               /*x_rid=*/"rid",
                               /*x_rtime=*/"rtime",
                               /*request_payload=*/{},
                               defaults);
  EXPECT_TRUE(image.validate().ok());
  EXPECT_EQ(image.generation_params.width, 1280);
  EXPECT_EQ(image.generation_params.height, 720);
  EXPECT_TRUE(image.generation_params.seed_is_set);
  EXPECT_EQ(image.generation_params.num_inference_steps, 6);
  EXPECT_FLOAT_EQ(image.generation_params.guidance_scale, 1.0f);
  EXPECT_EQ(image.generation_params.max_sequence_length, 4096);

  // The model policy needs to see unsupported overrides to reject them.
  request.mutable_parameters()->set_num_inference_steps(7);
  request.mutable_parameters()->set_guidance_scale(2.0f);
  const DiTRequestParams custom(request,
                                /*x_rid=*/"rid",
                                /*x_rtime=*/"rtime",
                                /*request_payload=*/{},
                                defaults);
  EXPECT_EQ(custom.generation_params.num_inference_steps, 7);
  EXPECT_FLOAT_EQ(custom.generation_params.guidance_scale, 2.0f);
}

TEST(DiTRequestParamsTest, LegacyImagesMapToOrderedUnknownSources) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  request.mutable_input()->add_images(kTinyPngBase64);
  request.mutable_input()->add_images(kTinyPngBase64);

  DiTRequestParams params(request, "rid", "rtime");

  ASSERT_TRUE(params.request_parse_status.ok());
  ASSERT_EQ(params.input_params.media_sources.size(), 2u);
  EXPECT_EQ(params.input_params.media_sources.at(0).name, "unknown");
  EXPECT_EQ(params.input_params.media_sources.at(1).name, "unknown");
  EXPECT_EQ(params.input_params.media_sources.at(0).modality, "image");
  EXPECT_TRUE(torch::equal(params.input_params.media_sources.at(0).tensor,
                           params.input_params.media_sources.at(1).tensor));
}

TEST(DiTRequestParamsTest, ImageSourcesSupportBase64AndBinaryInOrder) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::Input* input = request.mutable_input();
  xllm::proto::MediaSource* base64 = input->add_media_sources();
  base64->set_type("base64");
  base64->set_name("unknown");
  base64->set_modality("image");
  base64->set_base64(kTinyPngBase64);
  xllm::proto::MediaSource* binary = input->add_media_sources();
  binary->set_type("binary");
  binary->set_name("control_image");
  binary->set_modality("image");
  binary->mutable_binary()->set_offset(2);
  binary->mutable_binary()->set_length(TinyPngBytes().size());
  const std::string payload = "xx" + TinyPngBytes() + "trailing bytes";

  DiTRequestParams params(
      request, "rid", "rtime", xllm::BinaryPayload(payload));

  ASSERT_TRUE(params.request_parse_status.ok());
  ASSERT_EQ(params.input_params.media_sources.size(), 2u);
  EXPECT_EQ(params.input_params.media_sources.at(0).name, "unknown");
  EXPECT_EQ(params.input_params.media_sources.at(1).name, "control_image");
  EXPECT_TRUE(torch::equal(params.input_params.media_sources.at(0).tensor,
                           params.input_params.media_sources.at(1).tensor));
}

TEST(DiTRequestParamsTest, VideoImageSourcesAreDecoded) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  xllm::proto::VideoInput* input = request.mutable_input();
  const size_t image_size = TinyPngBytes().size();
  xllm::proto::MediaSource* first = input->add_media_sources();
  first->set_type("binary");
  first->set_name("image");
  first->set_modality("image");
  first->mutable_binary()->set_length(image_size);
  xllm::proto::MediaSource* last = input->add_media_sources();
  last->set_type("binary");
  last->set_name("last_image");
  last->set_modality("image");
  last->mutable_binary()->set_offset(image_size);
  last->mutable_binary()->set_length(image_size);
  const std::string payload = TinyPngBytes() + TinyPngBytes();

  DiTRequestParams params(
      request, "rid", "rtime", xllm::BinaryPayload(payload));

  ASSERT_TRUE(params.request_parse_status.ok());
  std::vector<torch::Tensor> images =
      params.input_params.media_sources.get({"image", "last_image"});
  EXPECT_EQ(images.size(), 2u);
}

TEST(DiTRequestParamsTest, MixedImageSourcesAndLegacyImagesPreserveOrder) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::Input* input = request.mutable_input();
  xllm::proto::MediaSource* base64 = input->add_media_sources();
  base64->set_type("base64");
  base64->set_name("first");
  base64->set_modality("image");
  base64->set_base64(kTinyPngBase64);
  xllm::proto::MediaSource* binary = input->add_media_sources();
  binary->set_type("binary");
  binary->set_name("second");
  binary->set_modality("image");
  binary->mutable_binary()->set_length(TinyPngBytes().size());
  input->add_images(kTinyPngBase64);

  DiTRequestParams params(
      request, "rid", "rtime", xllm::BinaryPayload(TinyPngBytes()));

  ASSERT_TRUE(params.request_parse_status.ok());
  ASSERT_EQ(params.input_params.media_sources.size(), 3u);
  EXPECT_EQ(params.input_params.media_sources.at(0).name, "first");
  EXPECT_EQ(params.input_params.media_sources.at(1).name, "second");
  EXPECT_EQ(params.input_params.media_sources.at(2).name, "unknown");
  EXPECT_TRUE(torch::equal(params.input_params.media_sources.at(0).tensor,
                           params.input_params.media_sources.at(1).tensor));
  EXPECT_TRUE(torch::equal(params.input_params.media_sources.at(1).tensor,
                           params.input_params.media_sources.at(2).tensor));
}

TEST(DiTRequestParamsTest, FailedParallelImageDecodeCommitsNoSources) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::Input* input = request.mutable_input();
  xllm::proto::MediaSource* valid = input->add_media_sources();
  valid->set_type("base64");
  valid->set_name("valid");
  valid->set_modality("image");
  valid->set_base64(kTinyPngBase64);
  xllm::proto::MediaSource* invalid = input->add_media_sources();
  invalid->set_type("base64");
  invalid->set_name("invalid");
  invalid->set_modality("image");
  std::string invalid_base64;
  butil::Base64Encode("not an image", &invalid_base64);
  invalid->set_base64(invalid_base64);

  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(params.input_params.media_sources.size(), 0u);
}

TEST(DiTRequestParamsTest, DuplicateImageSourceNamesArePreserved) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::Input* input = request.mutable_input();
  for (int32_t index = 0; index < 2; ++index) {
    xllm::proto::MediaSource* source = input->add_media_sources();
    source->set_type("base64");
    source->set_name("image");
    source->set_modality("image");
    source->set_base64(kTinyPngBase64);
  }

  DiTRequestParams params(request, "rid", "rtime");

  ASSERT_TRUE(params.request_parse_status.ok());
  EXPECT_EQ(params.input_params.media_sources.get({"image", "image"}).size(),
            2u);
}

TEST(DiTRequestParamsTest, RejectsOutOfBoundsBinaryImage) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::MediaSource* source =
      request.mutable_input()->add_media_sources();
  source->set_type("binary");
  source->set_name("image");
  source->set_modality("image");
  xllm::proto::BinaryRef* binary = source->mutable_binary();
  binary->set_offset(TinyPngBytes().size());
  binary->set_length(1);

  DiTRequestParams params(
      request, "rid", "rtime", xllm::BinaryPayload(TinyPngBytes()));

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, RejectsOverflowingBinaryImageRange) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::MediaSource* source =
      request.mutable_input()->add_media_sources();
  source->set_type("binary");
  source->set_name("image");
  source->set_modality("image");
  xllm::proto::BinaryRef* binary = source->mutable_binary();
  binary->set_offset(1);
  binary->set_length(std::numeric_limits<uint64_t>::max());

  DiTRequestParams params(
      request, "rid", "rtime", xllm::BinaryPayload(TinyPngBytes()));

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, RejectsEmptyImageSource) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  request.mutable_input()->add_media_sources();

  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, BinaryTensorInputMatchesContentsInput) {
  xllm::proto::ImageGenerationRequest contents_request = MakeImageRequest();
  xllm::proto::Tensor* contents_tensor =
      contents_request.mutable_input()->mutable_prompt_embed();
  contents_tensor->set_datatype("FP32");
  contents_tensor->add_shape(2);
  contents_tensor->mutable_contents()->add_fp32_contents(1.25f);
  contents_tensor->mutable_contents()->add_fp32_contents(-2.5f);
  DiTRequestParams contents_params(contents_request, "rid", "rtime");

  xllm::proto::ImageGenerationRequest binary_request = MakeImageRequest();
  xllm::proto::Tensor* binary_tensor =
      binary_request.mutable_input()->mutable_prompt_embed();
  binary_tensor->set_datatype("FP32");
  binary_tensor->add_shape(2);
  (*binary_tensor->mutable_parameters())["is_binary"].set_bool_param(true);
  (*binary_tensor->mutable_parameters())["offset"].set_int64_param(2);
  (*binary_tensor->mutable_parameters())["len"].set_int64_param(2 *
                                                                sizeof(float));
  const float values[] = {1.25f, -2.5f};
  std::string payload = "xx";
  payload.append(reinterpret_cast<const char*>(values), sizeof(values));
  DiTRequestParams binary_params(
      binary_request, "rid", "rtime", xllm::BinaryPayload(payload));

  ASSERT_TRUE(binary_params.request_parse_status.ok());
  EXPECT_TRUE(torch::equal(
      *binary_params.input_params.tensor_sources.get("prompt_embed"),
      *contents_params.input_params.tensor_sources.get("prompt_embed")));
}

TEST(DiTRequestParamsTest, VideoBinaryTensorInputMatchesContentsInput) {
  xllm::proto::VideoGenerationRequest contents_request = MakeVideoRequest();
  xllm::proto::Tensor* contents_tensor =
      contents_request.mutable_input()->mutable_prompt_embed();
  contents_tensor->set_datatype("FP32");
  contents_tensor->add_shape(2);
  contents_tensor->mutable_contents()->add_fp32_contents(1.25f);
  contents_tensor->mutable_contents()->add_fp32_contents(-2.5f);
  DiTRequestParams contents_params(contents_request, "rid", "rtime");

  xllm::proto::VideoGenerationRequest binary_request = MakeVideoRequest();
  xllm::proto::Tensor* binary_tensor =
      binary_request.mutable_input()->mutable_prompt_embed();
  binary_tensor->set_datatype("FP32");
  binary_tensor->add_shape(2);
  (*binary_tensor->mutable_parameters())["is_binary"].set_bool_param(true);
  (*binary_tensor->mutable_parameters())["offset"].set_int64_param(2);
  (*binary_tensor->mutable_parameters())["len"].set_int64_param(2 *
                                                                sizeof(float));
  const float values[] = {1.25f, -2.5f};
  std::string payload = "xx";
  payload.append(reinterpret_cast<const char*>(values), sizeof(values));
  DiTRequestParams binary_params(
      binary_request, "rid", "rtime", xllm::BinaryPayload(payload));

  ASSERT_TRUE(binary_params.request_parse_status.ok());
  EXPECT_TRUE(torch::equal(
      *binary_params.input_params.tensor_sources.get("prompt_embed"),
      *contents_params.input_params.tensor_sources.get("prompt_embed")));
}

TEST(DiTRequestParamsTest, PromptTokenTagsDecodeFromPromptEmbedParameters) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  xllm::proto::VideoInput* input = request.mutable_input();
  xllm::proto::Tensor* prompt_embed = input->mutable_prompt_embed();
  prompt_embed->set_datatype("FP32");
  prompt_embed->add_shape(2);
  prompt_embed->add_shape(2);
  for (int32_t index = 0; index < 4; ++index) {
    prompt_embed->mutable_contents()->add_fp32_contents(
        static_cast<float>(index));
  }
  xllm::proto::Parameter& prompt_token_tags =
      (*prompt_embed->mutable_parameters())["prompt_token_tags"];
  prompt_token_tags.add_int64_tensor_param(0);
  prompt_token_tags.add_int64_tensor_param(1);

  DiTRequestParams params(request, "rid", "rtime");

  ASSERT_TRUE(params.request_parse_status.ok());
  const std::optional<NamedTensorConstRef> parsed_prompt_embed =
      params.input_params.tensor_sources.get_named_tensor("prompt_embed");
  ASSERT_TRUE(parsed_prompt_embed.has_value());
  const std::vector<int64_t>* tags =
      xllm::get_tensor_parameter<std::vector<int64_t>>(
          parsed_prompt_embed->get().parameters, "prompt_token_tags");
  ASSERT_NE(tags, nullptr);
  EXPECT_EQ(*tags, std::vector<int64_t>({0, 1}));
}

TEST(DiTRequestParamsTest, ImageOutputTypeDefaultsAndValidates) {
  xllm::proto::ImageGenerationRequest default_request = MakeImageRequest();
  DiTRequestParams default_params(default_request, "rid", "rtime");
  EXPECT_EQ(default_params.output_type, "base64");

  xllm::proto::ImageGenerationRequest binary_request = MakeImageRequest();
  binary_request.mutable_parameters()->set_output_type("binary");
  DiTRequestParams binary_params(binary_request, "rid", "rtime");
  EXPECT_EQ(binary_params.output_type, "binary");
  EXPECT_TRUE(binary_params.request_parse_status.ok());

  xllm::proto::ImageGenerationRequest invalid_request = MakeImageRequest();
  invalid_request.mutable_parameters()->set_output_type("url");
  DiTRequestParams invalid_params(invalid_request, "rid", "rtime");
  EXPECT_EQ(invalid_params.validate().code(),
            xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, VideoOutputTypeDefaultsAndValidates) {
  xllm::proto::VideoGenerationRequest default_request = MakeVideoRequest();
  DiTRequestParams default_params(default_request, "rid", "rtime");
  EXPECT_EQ(default_params.output_type, "base64");

  xllm::proto::VideoGenerationRequest binary_request = MakeVideoRequest();
  binary_request.mutable_parameters()->set_output_type("binary");
  DiTRequestParams binary_params(binary_request, "rid", "rtime");
  EXPECT_EQ(binary_params.output_type, "binary");
  EXPECT_TRUE(binary_params.request_parse_status.ok());

  xllm::proto::VideoGenerationRequest invalid_request = MakeVideoRequest();
  invalid_request.mutable_parameters()->set_output_type("url");
  DiTRequestParams invalid_params(invalid_request, "rid", "rtime");
  EXPECT_EQ(invalid_params.validate().code(),
            xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, VideoReferenceAudioSupportsBase64AndBinary) {
  // Four mono PCM samples at 32 kHz.
  constexpr char kWavBase64[] =
      "UklGRiwAAABXQVZFZm10IBAAAAABAAEAAH0A"
      "AAD6AAACABAAZGF0YQgAAAAAAAAEAPwAAA==";
  std::string wav;
  ASSERT_TRUE(butil::Base64Decode(kWavBase64, &wav));

  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  xllm::proto::MediaSource* source =
      request.mutable_input()->add_media_sources();
  source->set_name("prompt_audio");
  source->set_modality("audio");
  source->set_type("base64");
  source->set_base64(kWavBase64);
  DiTRequestParams base64_params(request, "rid", "rtime");

  source->clear_base64();
  source->set_type("binary");
  source->mutable_binary()->set_offset(2);
  source->mutable_binary()->set_length(wav.size());
  DiTRequestParams binary_params(
      request, "rid", "rtime", xllm::BinaryPayload("xx" + wav));

  ASSERT_TRUE(base64_params.request_parse_status.ok());
  ASSERT_TRUE(binary_params.request_parse_status.ok());
  ASSERT_EQ(base64_params.input_params.media_sources.size(), 1u);
  ASSERT_EQ(binary_params.input_params.media_sources.size(), 1u);
  const auto& audio = base64_params.input_params.media_sources.at(0);
  EXPECT_EQ(audio.name, "prompt_audio");
  EXPECT_EQ(audio.modality, "audio");
  EXPECT_EQ(audio.tensor.scalar_type(), torch::kFloat32);
  EXPECT_EQ(audio.tensor.sizes().vec(), std::vector<int64_t>({2, 4}));
  EXPECT_TRUE(torch::equal(
      audio.tensor, binary_params.input_params.media_sources.at(0).tensor));
}

TEST(DiTRequestParamsTest, RejectsOutOfBoundsBinaryVideoReferenceAudio) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  xllm::proto::MediaSource* source =
      request.mutable_input()->add_media_sources();
  source->set_type("binary");
  source->set_name("prompt_audio");
  source->set_modality("audio");
  source->mutable_binary()->set_offset(1);
  source->mutable_binary()->set_length(std::numeric_limits<uint64_t>::max());

  DiTRequestParams params(request, "rid", "rtime", xllm::BinaryPayload("xx"));

  EXPECT_EQ(params.request_parse_status.code(),
            xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, RejectsBinaryTensorLengthMismatch) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::Tensor* tensor = request.mutable_input()->mutable_prompt_embed();
  tensor->set_datatype("FP32");
  tensor->add_shape(2);
  (*tensor->mutable_parameters())["is_binary"].set_bool_param(true);
  (*tensor->mutable_parameters())["offset"].set_int64_param(0);
  (*tensor->mutable_parameters())["len"].set_int64_param(sizeof(float));

  const std::string payload(sizeof(float), 0);
  DiTRequestParams params(
      request, "rid", "rtime", xllm::BinaryPayload(payload));

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsTest, RejectsMissingOrInvalidBinaryImagePayload) {
  xllm::proto::ImageGenerationRequest request = MakeImageRequest();
  xllm::proto::MediaSource* source =
      request.mutable_input()->add_media_sources();
  source->set_type("binary");
  source->set_name("image");
  source->set_modality("image");
  source->mutable_binary()->set_length(4);

  DiTRequestParams missing_params(request, "rid", "rtime");
  DiTRequestParams invalid_params(
      request, "rid", "rtime", xllm::BinaryPayload("nope"));

  EXPECT_EQ(missing_params.validate().code(),
            xllm::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(invalid_params.validate().code(),
            xllm::StatusCode::INVALID_ARGUMENT);
}

// ===========================================================================
// DiTGenerationParams equality
// ===========================================================================

TEST(DiTGenerationParamsEqualityTest, EqualParamsAreEqual) {
  DiTGenerationParams a;
  DiTGenerationParams b;

  EXPECT_EQ(a, b);
}

TEST(DiTGenerationParamsEqualityTest, DifferentSeedIsSetAreNotEqual) {
  DiTGenerationParams a;
  DiTGenerationParams b;
  a.seed_is_set = true;
  b.seed_is_set = false;

  EXPECT_NE(a, b);
}

// ===========================================================================
// MiniMax-H3 video boundary validation
// ===========================================================================

TEST(DiTRequestParamsVerifyTest, MiniMaxH3ValidVideoRequestPasses) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  request.mutable_parameters()->set_num_inference_steps(16);
  request.mutable_parameters()->set_size("1280*720");
  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.generation_params.num_videos_per_prompt, 1u);
  EXPECT_TRUE(params.validate().ok());
}

TEST(DiTRequestParamsVerifyTest, MiniMaxH3BoundsScheduleBeforeDispatch) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  request.mutable_parameters()->set_num_inference_steps(1000);
  DiTRequestParams valid(request, "rid", "rtime");
  EXPECT_TRUE(valid.validate().ok());
  request.mutable_parameters()->set_num_inference_steps(1001);
  DiTRequestParams excessive(request, "rid", "rtime");
  EXPECT_EQ(excessive.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsVerifyTest, MiniMaxH3NumVideosPerPromptRejected) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  request.mutable_parameters()->set_num_videos_per_prompt(2);
  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsVerifyTest, MiniMaxH3InvalidFrameCountRejected) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  request.mutable_parameters()->set_num_frames(0);
  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsVerifyTest, MiniMaxH3InvalidFpsRejected) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  request.mutable_parameters()->set_fps(0.0);
  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsVerifyTest, MiniMaxH3UnsupportedDurationRejected) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMax-H3");
  request.mutable_parameters()->set_num_frames(32);
  request.mutable_parameters()->set_fps(8.0);
  DiTRequestParams params(request, "rid", "rtime");

  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsVerifyTest, MiniMaxH3UnsupportedMediaNameRejected) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.set_model("MiniMaxH3ModularPipeline");
  xllm::proto::MediaSource* source =
      request.mutable_input()->add_media_sources();
  source->set_type("base64");
  source->set_name("bogus_source");
  source->set_modality("image");
  source->set_base64(kTinyPngBase64);
  DiTRequestParams params(request, "rid", "rtime");

  ASSERT_TRUE(params.request_parse_status.ok());
  EXPECT_EQ(params.validate().code(), xllm::StatusCode::INVALID_ARGUMENT);
}

TEST(DiTRequestParamsVerifyTest, NonMiniMaxVideoRequestSkipsH3Validation) {
  xllm::proto::VideoGenerationRequest request = MakeVideoRequest();
  request.mutable_parameters()->set_num_videos_per_prompt(2);
  request.mutable_parameters()->set_num_inference_steps(16);
  request.mutable_parameters()->set_size("1280*720");
  DiTRequestParams params(request, "rid", "rtime");

  // WanI2V does not opt into the MiniMax-H3 boundary rules.
  EXPECT_EQ(params.generation_params.num_videos_per_prompt, 2u);
  EXPECT_TRUE(params.validate().ok());
}

}  // namespace

TEST(CacheDiTRequestTest, OverridesPreserveFalseZeroAndMinusOne) {
  auto& config = DiTModelConfig::get_instance().cache;
  const CacheDiTOptions saved = config;
  config.enable_cache_dit(true);
  CacheDiTConfig defaults;
  defaults.fn_compute_blocks = 2;
  defaults.enable_taylorseer = true;
  config.cache_dit_params(defaults);
  xllm::proto::VideoGenerationRequest request;
  request.set_model("MiniMax-H3");
  const auto status = google::protobuf::util::JsonStringToMessage(
      R"({"enable_cache_dit":false,"cache_dit_params":{"Fn_compute_blocks":0,"Bn_compute_blocks":0,"max_warmup_steps":0,"residual_diff_threshold":0,"max_continuous_cached_steps":-1,"enable_taylorseer":false}})",
      request.mutable_parameters());
  EXPECT_TRUE(status.ok());
  const DiTRequestParams parsed(request, "", "");
  config = saved;
  EXPECT_TRUE(parsed.request_parse_status.ok());
  EXPECT_FALSE(parsed.generation_params.enable_cache_dit);
  const auto& effective = parsed.generation_params.cache_dit_params;
  EXPECT_EQ(effective.fn_compute_blocks, 0);
  EXPECT_EQ(effective.bn_compute_blocks, 0);
  EXPECT_EQ(effective.max_warmup_steps, 0);
  EXPECT_DOUBLE_EQ(effective.residual_diff_threshold, 0);
  EXPECT_EQ(effective.max_continuous_cached_steps, -1);
  EXPECT_FALSE(effective.enable_taylorseer);
  EXPECT_EQ(effective.taylorseer_order, 1);
}

TEST(CacheDiTRequestTest, RejectsUnknownAndNonfiniteParameters) {
  xllm::proto::VideoParameters params;
  EXPECT_FALSE(
      google::protobuf::util::JsonStringToMessage(
          R"({"cache_dit_params":{"num_inference_steps":10}})", &params)
          .ok());
  xllm::proto::VideoGenerationRequest request;
  request.mutable_parameters()
      ->mutable_cache_dit_params()
      ->set_residual_diff_threshold(std::numeric_limits<double>::infinity());
  const DiTRequestParams parsed(request, "", "");
  EXPECT_FALSE(parsed.request_parse_status.ok());
}

TEST(CacheDiTRequestTest, MissingFieldsInheritServiceValues) {
  auto& config = DiTModelConfig::get_instance().cache;
  const CacheDiTOptions saved = config;
  CacheDiTConfig defaults;
  defaults.fn_compute_blocks = 2;
  defaults.taylorseer_order = 2;
  config.cache_dit_params(defaults);
  xllm::proto::VideoGenerationRequest request;
  request.mutable_parameters()
      ->mutable_cache_dit_params()
      ->set_bn_compute_blocks(1);
  const DiTRequestParams parsed(request, "", "");
  config = saved;
  EXPECT_TRUE(parsed.request_parse_status.ok());
  EXPECT_EQ(parsed.generation_params.cache_dit_params.fn_compute_blocks, 2);
  EXPECT_EQ(parsed.generation_params.cache_dit_params.bn_compute_blocks, 1);
  EXPECT_EQ(parsed.generation_params.cache_dit_params.taylorseer_order, 2);
}

TEST(CacheDiTRequestTest, RejectsZeroFnWhenEnabled) {
  xllm::proto::VideoGenerationRequest request;
  request.mutable_parameters()->set_enable_cache_dit(true);
  request.mutable_parameters()
      ->mutable_cache_dit_params()
      ->set_fn_compute_blocks(0);
  const DiTRequestParams parsed(request, "", "");
  EXPECT_FALSE(parsed.request_parse_status.ok());
  EXPECT_NE(parsed.request_parse_status.message().find("Fn_compute_blocks"),
            std::string::npos);
}

TEST(CacheDiTRequestTest, EnabledCacheRequiresPythonEagerResidentExecution) {
  auto& model_config = xllm::ModelConfig::get_instance();
  auto& execution_config = xllm::ExecutionConfig::get_instance();
  auto& load_config = xllm::LoadConfig::get_instance();
  const xllm::ModelConfig saved_model_config = model_config;
  const xllm::ExecutionConfig saved_execution_config = execution_config;
  const xllm::LoadConfig saved_load_config = load_config;

  xllm::proto::VideoGenerationRequest request;
  request.mutable_parameters()->set_enable_cache_dit(true);
  model_config.model_impl("python");
  execution_config.enable_graph(false);
  load_config.enable_rolling_load(false);
  const DiTRequestParams eager_request(request, /*x_rid=*/"", /*x_rtime=*/"");

  model_config.model_impl("cpp");
  const DiTRequestParams cpp_request(request, /*x_rid=*/"", /*x_rtime=*/"");
  model_config.model_impl("python");
  execution_config.enable_graph(true);
  const DiTRequestParams graph_request(request, /*x_rid=*/"", /*x_rtime=*/"");
  execution_config.enable_graph(false);
  load_config.enable_rolling_load(true);
  const DiTRequestParams rolling_request(request, /*x_rid=*/"", /*x_rtime=*/"");

  model_config = saved_model_config;
  execution_config = saved_execution_config;
  load_config = saved_load_config;

  EXPECT_TRUE(eager_request.request_parse_status.ok());
  EXPECT_TRUE(eager_request.generation_params.enable_cache_dit);
  EXPECT_FALSE(cpp_request.request_parse_status.ok());
  EXPECT_FALSE(graph_request.request_parse_status.ok());
  EXPECT_FALSE(rolling_request.request_parse_status.ok());
}

}  // namespace xllm_omni
