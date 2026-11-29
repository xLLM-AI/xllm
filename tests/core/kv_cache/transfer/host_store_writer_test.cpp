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

#include "core/kv_cache/transfer/host_store_writer.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xllm {
namespace {

using namespace std::chrono_literals;

TEST(HostStoreWriterTest, HoldsCompletionAndDrainsAcceptedWritesInOrder) {
  std::promise<void> started;
  std::promise<void> release;
  auto gate = release.get_future();
  std::vector<int32_t> completed;
  completed.reserve(/*new_cap=*/2);
  auto first = folly::SemiFuture<uint32_t>::makeEmpty();
  auto second = folly::SemiFuture<uint32_t>::makeEmpty();
  {
    HostStoreWriter writer(/*max_blocks=*/3);
    first = writer.submit(/*blocks=*/2, [&] {
      started.set_value();
      gate.wait();
      completed.push_back(/*value=*/1);
      return 2;
    });
    started.get_future().wait();
    second = writer.submit(/*blocks=*/1, [&] {
      completed.push_back(/*value=*/2);
      return 1;
    });
    EXPECT_FALSE(first.isReady());
    EXPECT_FALSE(second.isReady());
    release.set_value();
  }
  EXPECT_TRUE(first.isReady());
  EXPECT_TRUE(second.isReady());
  EXPECT_EQ(std::move(first).get(), 2U);
  EXPECT_EQ(std::move(second).get(), 1U);
  EXPECT_EQ(completed, (std::vector<int32_t>{1, 2}));
}

TEST(HostStoreWriterTest, CountsBothRunningAndQueuedBlocksAgainstCapacity) {
  HostStoreWriter writer(/*max_blocks=*/4);
  std::promise<void> release;
  auto gate = release.get_future();
  auto running = writer.submit(/*blocks=*/2, [&] {
    gate.wait();
    return 2U;
  });
  auto queued = writer.submit(/*blocks=*/1, [] { return 1U; });
  std::promise<void> submitting;
  auto next = std::async(std::launch::async, [&] {
    submitting.set_value();
    return writer.submit(/*blocks=*/2, [] { return 2U; });
  });
  submitting.get_future().wait();
  EXPECT_EQ(next.wait_for(20ms), std::future_status::timeout);
  release.set_value();
  EXPECT_EQ(std::move(running).get(), 2U);
  EXPECT_EQ(std::move(queued).get(), 1U);
  EXPECT_EQ(next.get().get(), 2U);
}

TEST(HostStoreWriterTest, OversizedWriteHoldsCreditsAndReleasesThemOnFailure) {
  HostStoreWriter writer(/*max_blocks=*/2);
  std::promise<void> release;
  auto gate = release.get_future();
  auto oversized = writer.submit(/*blocks=*/3, [&]() -> uint32_t {
    gate.wait();
    throw std::runtime_error("backend PUT failed");
  });
  std::promise<void> submitting;
  auto next = std::async(std::launch::async, [&] {
    submitting.set_value();
    return writer.submit(/*blocks=*/1, [] { return 1U; });
  });
  submitting.get_future().wait();
  EXPECT_EQ(next.wait_for(20ms), std::future_status::timeout);
  release.set_value();
  EXPECT_THROW(std::move(oversized).get(), std::runtime_error);
  EXPECT_EQ(next.get().get(), 1U);
}

}  // namespace
}  // namespace xllm
