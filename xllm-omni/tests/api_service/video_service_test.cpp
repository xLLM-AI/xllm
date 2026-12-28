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

#include <brpc/callback.h>
#include <brpc/controller.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "xllm-omni/api_service/generation_service.h"
#include "xllm-omni/api_service/video_jobs_service.h"
#include "xllm-omni/core/framework/request/dit_request.h"
#include "xllm-omni/proto/video_generation.pb.h"
#include "xllm/core/common/rate_limiter.h"

namespace xllm_omni {
namespace {

class NoopClosure final : public google::protobuf::Closure {
 public:
  void Run() override {}
};

TEST(RequestIdTest, VideoAdmissionRollsBackFailedSubmissionAndPreservesId) {
  xllm::RateLimiter limiter(/*max_concurrent_requests=*/3);
  ASSERT_TRUE(limiter.acquire(/*num_requests=*/2).ok());
  brpc::Controller controller;
  controller.http_request().SetHeader("x-request-id", "legacy");
  xllm::proto::VideoGenerationRequest request;
  xllm::proto::VideoGenerationResponse response;
  NoopClosure done;
  VideoGenerationCall call(&controller,
                           &done,
                           &request,
                           &response,
                           /*use_arena=*/true,
                           /*is_http_request=*/true);
  auto fail = [] { throw std::runtime_error("submission failed"); };
  EXPECT_THROW(call.submit_with_admission(limiter, fail), std::runtime_error);
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 2);

  ASSERT_TRUE(limiter.acquire().ok());
  call.submit_with_admission(limiter, [] { FAIL() << "over-admitted"; });
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 3);
  EXPECT_EQ(controller.http_response().status_code(), 429);
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"), "legacy");
}

TEST(VideoAdmissionTest, HoldsSlotUntilRpcCompletionEvenOnCancellation) {
  xllm::RateLimiter limiter(/*max_concurrent_requests=*/1);
  for (bool cancel : {false, true}) {
    brpc::Controller controller;
    xllm::proto::VideoGenerationRequest request;
    xllm::proto::VideoGenerationResponse response;
    int32_t slots_at_completion = -1;
    auto* done = brpc::NewCallback(
        +[](xllm::RateLimiter* limiter, int32_t* count) {
          *count = limiter->get_num_concurrent_requests();
        },
        &limiter,
        &slots_at_completion);
    auto call = std::make_shared<VideoGenerationCall>(
        &controller, done, &request, &response, /*use_arena=*/true);
    std::unique_ptr<DiTRequest> pending;
    call->submit_with_admission(limiter, [&] {
      DiTRequestState state(
          {},
          {},
          [call](const DiTRequestOutput& /*unused*/) { return true; },
          DiTRequestKind::kVideo,
          call.get());
      pending = std::make_unique<DiTRequest>("request",
                                             call->get_x_request_id(),
                                             call->get_x_request_time(),
                                             std::move(state),
                                             DiTRequestSlot(limiter));
    });
    ASSERT_NE(pending, nullptr);
    call.reset();
    if (cancel) {
      pending->set_cancel();
    }
    EXPECT_EQ(limiter.get_num_concurrent_requests(), 1);
    pending.reset();
    EXPECT_EQ(slots_at_completion, 1);
    EXPECT_EQ(limiter.get_num_concurrent_requests(), 0);
  }
}

TEST(VideoHttpResponseTest, OnlySyncPostRestrictsOutputCount) {
  using api_service::VideoHttpResponse;
  brpc::Controller ctrl;
  auto& request = ctrl.http_request();
  request.set_method(brpc::HTTP_METHOD_POST);
  for (const char* path :
       {"/v1/videos", "/v1/video/generation", "/v1/videos/video_123"}) {
    request.uri().SetHttpURL(path);
    EXPECT_FALSE(VideoHttpResponse::is_sync(request));
    EXPECT_EQ(VideoHttpResponse::validate_outputs(request, 2), nullptr);
  }
  request.uri().SetHttpURL("/v1/videos/sync?foo=bar");
  EXPECT_TRUE(VideoHttpResponse::is_sync(request));
  EXPECT_EQ(VideoHttpResponse::validate_outputs(request, 1), nullptr);
  EXPECT_NE(VideoHttpResponse::validate_outputs(request, 2), nullptr);
  request.set_method(brpc::HTTP_METHOD_GET);
  EXPECT_FALSE(VideoHttpResponse::is_sync(request));
}

TEST(VideoHttpResponseTest, DefersCompletionAndPreservesBinaryPayload) {
  brpc::Controller ctrl;
  int32_t calls = 0;
  const std::string video(
      "\0\0\0\x18"
      "ftypmp42",
      12);
  {
    api_service::VideoHttpResponse response(
        &ctrl, brpc::NewCallback(+[](int32_t* count) { ++*count; }, &calls));
    response.write_video(video);
    EXPECT_EQ(calls, 0);
  }
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(ctrl.http_response().status_code(), 200);
  EXPECT_EQ(ctrl.http_response().content_type(), "video/mp4");
  EXPECT_EQ(ctrl.response_attachment().to_string(), video);
}

}  // namespace
}  // namespace xllm_omni
