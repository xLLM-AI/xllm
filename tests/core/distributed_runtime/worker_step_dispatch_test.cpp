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

#include "core/distributed_runtime/worker_step_dispatch.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/runtime/forward_params.h"

namespace xllm {
namespace {

RawForwardOutput output_for_worker(int64_t worker_id) {
  RawForwardOutput output;
  output.prepared_token = worker_id;
  output.expert_load_data = {worker_id * 7};
  return output;
}

class RecordingStepWorker final : public WorkerClient {
 public:
  explicit RecordingStepWorker(int64_t worker_id) : worker_id_(worker_id) {}

  folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput& input,
      std::shared_ptr<ForwardInputEncoding> encoding) override {
    seen_input_ = &input;
    encoding_ = std::move(encoding);
    return response();
  }

  folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_step_result_async() override {
    ++result_calls_;
    return response();
  }

  int32_t result_calls_ = 0;
  const void* seen_input_ = nullptr;
  std::shared_ptr<ForwardInputEncoding> encoding_;
  bool rpc_failure_ = false;
  bool absent_output_ = false;

 private:
  folly::SemiFuture<std::optional<RawForwardOutput>> response() {
    folly::Promise<std::optional<RawForwardOutput>> promise;
    auto future = promise.getSemiFuture();
    if (rpc_failure_) {
      promise.setException(std::runtime_error("worker RPC error"));
    } else if (absent_output_) {
      promise.setValue(std::nullopt);
    } else {
      promise.setValue(output_for_worker(worker_id_));
    }
    return future;
  }

  int64_t worker_id_;
};

class WorkerStepDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }

  void make_workers(uint32_t count) {
    workers_.reserve(count);
    recordings_.reserve(count);
    for (uint32_t rank = 0; rank < count; ++rank) {
      auto worker = std::make_shared<RecordingStepWorker>(rank);
      workers_.emplace_back(worker);
      recordings_.emplace_back(std::move(worker));
    }
  }

  std::vector<ForwardInput> inputs_{2};
  std::vector<std::shared_ptr<WorkerClient>> workers_;
  std::vector<std::shared_ptr<RecordingStepWorker>> recordings_;
};

TEST_F(WorkerStepDispatchTest, SharesFullDpInputAndEncodingAcrossTpCpWorkers) {
  this->make_workers(/*count=*/6);
  inputs_[1] = ForwardInput(/*is_multimodal=*/true);
  auto results = dispatch_worker_step(workers_, inputs_);
  ASSERT_EQ(results.size(), 6u);
  for (uint32_t rank = 0; rank < 6; ++rank) {
    const uint32_t dp_rank = rank / 3;
    EXPECT_EQ(this->recordings_[rank]->seen_input_, &inputs_[dp_rank]);
    EXPECT_NE(this->recordings_[rank]->encoding_, nullptr);
    EXPECT_EQ(this->recordings_[rank]->encoding_,
              this->recordings_[dp_rank * 3]->encoding_);
    EXPECT_EQ(results[rank].value()->prepared_token, rank);
  }
  EXPECT_NE(this->recordings_[0]->encoding_, this->recordings_[3]->encoding_);
}

TEST_F(WorkerStepDispatchTest, AvoidsEncodingCacheForSingleWorkerGroups) {
  this->make_workers(/*count=*/2);
  dispatch_worker_step(workers_, inputs_);
  EXPECT_EQ(this->recordings_[0]->encoding_, nullptr);
  EXPECT_EQ(this->recordings_[1]->encoding_, nullptr);
}

TEST_F(WorkerStepDispatchTest, EmptyShardsStillRequireWorkerResults) {
  this->make_workers(/*count=*/4);
  recordings_[3]->absent_output_ = true;
  EXPECT_DEATH(dispatch_worker_step(workers_, inputs_),
               "missing result from worker rank 3");
  EXPECT_DEATH(collect_worker_step_results(workers_, /*stride=*/1),
               "result has no value at rank 3");
}

TEST_F(WorkerStepDispatchTest, RejectsRpcFailureOnNonDriverWorker) {
  this->make_workers(/*count=*/4);
  this->recordings_[1]->rpc_failure_ = true;
  EXPECT_DEATH(dispatch_worker_step(workers_, inputs_),
               "Failed to execute model, worker RPC failed");
  EXPECT_DEATH(collect_worker_step_results(workers_, /*stride=*/1),
               "Failed to get last step results, result has no value");
}

TEST_F(WorkerStepDispatchTest, CollectsDriversWithTheFullTpCpStride) {
  this->make_workers(/*count=*/6);
  auto results = collect_worker_step_results(this->workers_, /*stride=*/3);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].value()->prepared_token, 0);
  EXPECT_EQ(results[1].value()->prepared_token, 3);
  for (uint32_t rank = 0; rank < 6; ++rank) {
    EXPECT_EQ(this->recordings_[rank]->result_calls_, rank % 3 == 0 ? 1 : 0);
  }
}

TEST_F(WorkerStepDispatchTest, CollectsAllShardOutputsWithoutConsumingThem) {
  this->make_workers(/*count=*/4);
  auto results = collect_worker_step_results(this->workers_, /*stride=*/1);
  ASSERT_EQ(results.size(), 4u);
  for (uint32_t rank = 0; rank < 4; ++rank) {
    EXPECT_EQ(results[rank].value().value().expert_load_data,
              (std::vector<int64_t>{rank * 7}));
  }
}

}  // namespace
}  // namespace xllm
