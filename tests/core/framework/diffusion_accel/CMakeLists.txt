include(cc_test)

cc_test(
  NO_NPU_RUNTIME
  NAME
    diffusion_accel_strategy_test
  SRCS
    diffusion_accel_strategy_test.cpp
  DEPS
    :diffusion_accel
    GTest::gtest_main
)
