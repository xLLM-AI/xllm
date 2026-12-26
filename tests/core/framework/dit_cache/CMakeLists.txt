include(cc_test)

cc_test(
  NO_NPU_RUNTIME
  NAME
    diffusion_accel_policy_test
  SRCS
    diffusion_accel_policy_test.cpp
  DEPS
    :dit_cache
    GTest::gtest_main
)
