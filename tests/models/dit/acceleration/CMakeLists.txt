include(cc_test)

cc_test(
  NAME
    diffusion_acceleration_test
  SRCS
    diffusion_acceleration_test.cpp
  DEPS
    :dit_acceleration
    torch
    GTest::gtest_main
)
