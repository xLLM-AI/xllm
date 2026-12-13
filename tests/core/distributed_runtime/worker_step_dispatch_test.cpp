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
#include <functional>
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
    ++step_calls_;
    seen_input_ = &input;
    encoding_ = std::move(encoding);
    auto future = response();
    if (after_dispatch_) {
      after_dispatch_();
    }
    return future;
  }

  folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_llm_step_result_async() override {
    ++result_calls_;
    return response();
  }

  int32_t step_calls_ = 0;
  int32_t result_calls_ = 0;
  const ForwardInput* seen_input_ = nullptr;
  std::shared_ptr<ForwardInputEncoding> encoding_;
  bool rpc_failure_ = false;
  bool absent_output_ = false;
  bool empty_output_ = false;
  std::shared_ptr<folly::Promise<std::optional<RawForwardOutput>>> pending_;
  std::function<void()> after_dispatch_;

 private:
  folly::SemiFuture<std::optional<RawForwardOutput>> response() {
    if (pending_) {
      return pending_->getSemiFuture();
    }
    folly::Promise<std::optional<RawForwardOutput>> promise;
    auto future = promise.getSemiFuture();
    if (rpc_failure_) {
      promise.setException(std::runtime_error("worker RPC error"));
    } else if (absent_output_) {
      promise.setValue(std::nullopt);
    } else if (empty_output_) {
      promise.setValue(RawForwardOutput{});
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

  void expect_calls(uint32_t rank, int32_t steps, int32_t results) {
    EXPECT_EQ(recordings_[rank]->step_calls_, steps);
    EXPECT_EQ(recordings_[rank]->result_calls_, results);
  }

  WorkerClientList workers_;
  std::vector<std::shared_ptr<RecordingStepWorker>> recordings_;
};

TEST_F(WorkerStepDispatchTest, SharesFullDpInputAndEncodingAcrossTpCpWorkers) {
  make_workers(/*count=*/6);
  std::vector<ForwardInput> inputs(2);
  inputs[0].token_ids = torch::tensor({11, 12, 13}, torch::kInt32);
  inputs[1].token_ids = torch::tensor({21, 22, 23, 24}, torch::kInt32);
  auto results = dispatch_worker_step(workers_, inputs);
  ASSERT_EQ(results.size(), 6u);
  for (uint32_t rank = 0; rank < 6; ++rank) {
    const uint32_t dp_rank = rank / 3;
    expect_calls(rank, /*steps=*/1, /*results=*/0);
    EXPECT_EQ(recordings_[rank]->seen_input_, &inputs[dp_rank]);
    EXPECT_NE(recordings_[rank]->encoding_, nullptr);
    EXPECT_EQ(recordings_[rank]->encoding_,
              recordings_[dp_rank * 3]->encoding_);
    ASSERT_TRUE(results[rank].hasValue());
    ASSERT_TRUE(results[rank].value().has_value());
    EXPECT_EQ(results[rank].value()->prepared_token, rank);
  }
  EXPECT_NE(recordings_[0]->encoding_, recordings_[3]->encoding_);
}

TEST_F(WorkerStepDispatchTest, AvoidsEncodingCacheForSingleWorkerGroups) {
  make_workers(/*count=*/2);
  std::vector<ForwardInput> inputs(2);
  const auto results = dispatch_worker_step(workers_, inputs);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(recordings_[0]->encoding_, nullptr);
  EXPECT_EQ(recordings_[1]->encoding_, nullptr);
}

TEST_F(WorkerStepDispatchTest, AcceptsCompletedEmptyShards) {
  make_workers(/*count=*/4);
  std::vector<ForwardInput> inputs(2);
  inputs[0].token_ids = torch::tensor({11, 12}, torch::kInt32);
  recordings_[2]->empty_output_ = true;
  recordings_[3]->empty_output_ = true;
  auto results = dispatch_worker_step(workers_, inputs);
  ASSERT_EQ(results.size(), 4u);
  for (uint32_t rank = 2; rank < 4; ++rank) {
    expect_calls(rank, /*steps=*/1, /*results=*/0);
    EXPECT_EQ(recordings_[rank]->seen_input_, &inputs[1]);
    ASSERT_TRUE(results[rank].value().has_value());
    EXPECT_TRUE(results[rank].value()->outputs.empty());
  }
}

TEST_F(WorkerStepDispatchTest, RetainsWorkerOrderForReversedRpcCompletion) {
  make_workers(/*count=*/4);
  for (const auto& worker : recordings_) {
    worker->pending_ =
        std::make_shared<folly::Promise<std::optional<RawForwardOutput>>>();
  }
  recordings_.back()->after_dispatch_ = [&]() {
    for (int32_t rank = 3; rank >= 0; --rank) {
      recordings_[rank]->pending_->setValue(output_for_worker(rank));
    }
  };
  std::vector<ForwardInput> inputs(2);
  auto results = dispatch_worker_step(workers_, inputs);
  ASSERT_EQ(results.size(), 4u);
  for (uint32_t rank = 0; rank < 4; ++rank) {
    ASSERT_TRUE(results[rank].value().has_value());
    EXPECT_EQ(results[rank].value()->prepared_token, rank);
    EXPECT_EQ(results[rank].value()->expert_load_data,
              (std::vector<int64_t>{rank * 7}));
  }
}

TEST_F(WorkerStepDispatchTest, RejectsUnevenWorkerGroups) {
  make_workers(/*count=*/4);
  std::vector<ForwardInput> inputs(3);
  EXPECT_DEATH(dispatch_worker_step(workers_, inputs), "Check failed");
}

TEST_F(WorkerStepDispatchTest, RejectsRpcFailureOnNonDriverWorker) {
  make_workers(/*count=*/4);
  recordings_[1]->rpc_failure_ = true;
  std::vector<ForwardInput> inputs(2);
  EXPECT_DEATH(dispatch_worker_step(workers_, inputs),
               "Failed to execute model, worker RPC failed");
}

TEST_F(WorkerStepDispatchTest, RejectsMissingNonDriverResultBeforeReturning) {
  make_workers(/*count=*/4);
  std::vector<ForwardInput> inputs(2);
  inputs[0].token_ids = torch::tensor({11, 12}, torch::kInt32);
  recordings_[1]->absent_output_ = true;
  EXPECT_DEATH(dispatch_worker_step(workers_, inputs),
               "missing result from worker rank 1");
}

TEST_F(WorkerStepDispatchTest, RejectsTransportFailureEvenOnEmptyShard) {
  make_workers(/*count=*/4);
  std::vector<ForwardInput> inputs(2);
  inputs[0].token_ids = torch::tensor({11, 12}, torch::kInt32);
  recordings_[2]->absent_output_ = true;
  EXPECT_DEATH(dispatch_worker_step(workers_, inputs),
               "missing result from worker rank 2");
}

TEST_F(WorkerStepDispatchTest, RejectsMissingOverlapResultFromEplbNonDriver) {
  make_workers(/*count=*/4);
  recordings_[3]->absent_output_ = true;
  EXPECT_DEATH(collect_worker_step_results(
                   workers_,
                   /*stride=*/1,
                   &WorkerClient::get_last_llm_step_result_async),
               "result has no value at rank 3");
}

TEST_F(WorkerStepDispatchTest, CollectsDriversWithTheFullTpCpStride) {
  make_workers(/*count=*/6);
  auto results = collect_worker_step_outputs(
      workers_,
      BatchGroup(/*dp_size=*/2),
      /*eplb=*/nullptr,
      &WorkerClient::get_last_llm_step_result_async);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].prepared_token, 0);
  EXPECT_EQ(results[1].prepared_token, 3);
  for (uint32_t rank = 0; rank < 6; ++rank) {
    expect_calls(rank,
                 /*steps=*/0,
                 /*results=*/rank % 3 == 0 ? 1 : 0);
  }
}

TEST_F(WorkerStepDispatchTest, CollectsAllShardOutputsWithoutConsumingThem) {
  make_workers(/*count=*/4);
  auto results = collect_worker_step_results(
      workers_, /*stride=*/1, &WorkerClient::get_last_llm_step_result_async);
  ASSERT_EQ(results.size(), 4u);
  for (uint32_t rank = 0; rank < 4; ++rank) {
    expect_calls(rank, /*steps=*/0, /*results=*/1);
    EXPECT_EQ(results[rank].value()->prepared_token, rank);
    EXPECT_EQ(results[rank].value()->expert_load_data,
              (std::vector<int64_t>{rank * 7}));
  }
}

TEST_F(WorkerStepDispatchTest, RejectsMissingCollectedDriverOutput) {
  make_workers(/*count=*/4);
  recordings_[2]->absent_output_ = true;
  EXPECT_DEATH(collect_worker_step_results(
                   workers_,
                   /*stride=*/2,
                   &WorkerClient::get_last_llm_step_result_async),
               "Failed to get last step results, result has no value");
}

TEST_F(WorkerStepDispatchTest, RejectsCollectedDriverRpcFailure) {
  make_workers(/*count=*/4);
  recordings_[2]->rpc_failure_ = true;
  EXPECT_DEATH(collect_worker_step_results(
                   workers_,
                   /*stride=*/2,
                   &WorkerClient::get_last_llm_step_result_async),
               "Failed to get last step results, result has no value");
}

TEST_F(WorkerStepDispatchTest, HasNoOutputsOnAnEngineWithoutWorkers) {
  auto results = collect_worker_step_outputs(
      workers_,
      BatchGroup(/*dp_size=*/2),
      /*eplb=*/nullptr,
      &WorkerClient::get_last_llm_step_result_async);
  EXPECT_TRUE(results.empty());
}

}  // namespace
}  // namespace xllm
