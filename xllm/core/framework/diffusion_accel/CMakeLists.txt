include(cc_library)

cc_library(
  NAME
    diffusion_accel
  HDRS
    diffusion_accel_options.h
    diffusion_accel_strategy.h
  SRCS
    diffusion_accel_strategy.cpp
  DEPS
    torch
    glog::glog
    parallel_state
)
