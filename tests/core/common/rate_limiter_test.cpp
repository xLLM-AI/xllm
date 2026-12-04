#include "core/common/rate_limiter.h"

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <thread>

#include "core/framework/config/service_config.h"
#include "core/util/scope_guard.h"

namespace xllm {

TEST(RequestLimiterTest, Basic) {
  RateLimiter rate_limiter(/*max_concurrent_requests=*/1);

  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  EXPECT_TRUE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  rate_limiter.decrease_one_request();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  rate_limiter.decrease_one_request();
}

TEST(RequestLimiterTest, NoLimitWhenMaxIsZero) {
  RateLimiter rate_limiter(/*max_concurrent_requests=*/0);

  for (int i = 0; i < 100; ++i) {
    EXPECT_FALSE(rate_limiter.is_limited());
  }
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 100);

  for (int i = 0; i < 100; ++i) {
    rate_limiter.decrease_one_request();
  }
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
}

TEST(RequestLimiterTest, SleepBlocksAcquisition) {
  RateLimiter rate_limiter(/*max_concurrent_requests=*/10);

  EXPECT_TRUE(rate_limiter.try_set_sleeping());
  EXPECT_TRUE(rate_limiter.is_sleeping());
  // is_limited returns true (reject) while sleeping and does NOT change the
  // sleep sentinel or increment anything.
  EXPECT_TRUE(rate_limiter.is_limited());
  EXPECT_TRUE(rate_limiter.is_sleeping());

  EXPECT_TRUE(rate_limiter.try_wakeup());
  EXPECT_FALSE(rate_limiter.is_sleeping());
  EXPECT_FALSE(rate_limiter.is_limited());
  rate_limiter.decrease_one_request();
}

TEST(RequestLimiterTest, AdmissionPreservesRejectionReasonAndCounter) {
  RateLimiter rate_limiter(/*max_concurrent_requests=*/1);

  EXPECT_TRUE(rate_limiter.acquire().ok());
  for (int32_t attempt = 0; attempt < 3; ++attempt) {
    const Status status = rate_limiter.acquire();
    EXPECT_EQ(status.code(), StatusCode::RATE_LIMITED);
    EXPECT_EQ(status.message(),
              "The number of concurrent requests has reached the limit.");
    EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);
  }
  EXPECT_FALSE(rate_limiter.try_set_sleeping());
  rate_limiter.decrease_one_request();
  EXPECT_TRUE(rate_limiter.try_set_sleeping());
  const Status sleeping = rate_limiter.acquire();
  EXPECT_EQ(sleeping.code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), RateLimiter::kSleeping);
  EXPECT_TRUE(rate_limiter.try_wakeup());
  // The returned rejection reason is not a subsequent sleep-state snapshot.
  EXPECT_EQ(sleeping.code(), StatusCode::UNAVAILABLE);
  EXPECT_TRUE(rate_limiter.acquire().ok());
  rate_limiter.decrease_one_request();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
}

TEST(RequestLimiterTest, BatchSlotsReleaseIndividuallyBeforeSleep) {
  RateLimiter limiter(/*max_concurrent_requests=*/3);

  ASSERT_TRUE(limiter.acquire(2).ok());
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 2);
  limiter.decrease_one_request();
  EXPECT_FALSE(limiter.try_set_sleeping());
  limiter.decrease_one_request();
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 0);
  ASSERT_TRUE(limiter.try_set_sleeping());
  EXPECT_EQ(limiter.acquire(2).code(), StatusCode::UNAVAILABLE);
  EXPECT_TRUE(limiter.try_wakeup());
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 0);
}

TEST(RequestLimiterTest, BatchRejectionDoesNotReservePartialCapacity) {
  RateLimiter limiter(/*max_concurrent_requests=*/3);

  ASSERT_TRUE(limiter.acquire(2).ok());
  EXPECT_EQ(limiter.acquire(2).code(), StatusCode::RATE_LIMITED);
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 2);
  ASSERT_TRUE(limiter.acquire().ok());
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 3);
  for (int32_t index = 0; index < 3; ++index) {
    limiter.decrease_one_request();
  }
  EXPECT_TRUE(limiter.try_set_sleeping());
}

TEST(RequestLimiterTest, ConcurrentBatchesReserveWholeRequests) {
  RateLimiter limiter(/*max_concurrent_requests=*/3);
  std::barrier start(3);
  std::atomic<int32_t> accepted{0};
  const auto reserve = [&] {
    start.arrive_and_wait();
    if (limiter.acquire(2).ok()) {
      accepted.fetch_add(1, std::memory_order_relaxed);
    }
  };
  std::thread first(reserve);
  std::thread second(reserve);
  start.arrive_and_wait();
  first.join();
  second.join();

  EXPECT_EQ(accepted.load(), 1);
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 2);
  limiter.decrease_one_request();
  limiter.decrease_one_request();
  EXPECT_TRUE(limiter.try_set_sleeping());
}

TEST(RequestLimiterTest, InstanceLimitsRemainIndependentOfGlobalConfig) {
  auto& config = ServiceConfig::get_instance();
  const int32_t previous_limit = config.max_concurrent_requests();
  ScopeGuard restore([&] { config.max_concurrent_requests(previous_limit); });
  config.max_concurrent_requests(1);
  RateLimiter first(/*max_concurrent_requests=*/1);
  RateLimiter second(/*max_concurrent_requests=*/3);

  ASSERT_TRUE(first.acquire().ok());
  ASSERT_TRUE(second.acquire(2).ok());
  config.max_concurrent_requests(0);
  EXPECT_EQ(first.acquire().code(), StatusCode::RATE_LIMITED);
  ASSERT_TRUE(second.acquire().ok());
  EXPECT_EQ(second.acquire().code(), StatusCode::RATE_LIMITED);
  EXPECT_EQ(first.get_num_concurrent_requests(), 1);
  EXPECT_EQ(second.get_num_concurrent_requests(), 3);
  first.decrease_one_request();
  for (int32_t i = 0; i < 3; ++i) {
    second.decrease_one_request();
  }
}

TEST(RequestLimiterTest, NonPositiveLimitsPreserveCounterRange) {
  for (const int32_t limit : {0, -1}) {
    SCOPED_TRACE(limit);
    RateLimiter limiter(limit);
    ASSERT_TRUE(limiter.acquire(INT32_MAX).ok());
    EXPECT_EQ(limiter.acquire().code(), StatusCode::RATE_LIMITED);
    EXPECT_EQ(limiter.get_num_concurrent_requests(), INT32_MAX);
  }
}

}  // namespace xllm
