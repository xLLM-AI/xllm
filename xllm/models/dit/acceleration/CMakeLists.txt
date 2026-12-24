include(cc_library)

cc_library(
  NAME
    dit_acceleration
  HDRS
    diffusion_acceleration.h
  SRCS
    diffusion_acceleration.cpp
  DEPS
    torch
)

cc_library(
  NAME
    dit_acceleration_parallel
  HDRS
    process_group_decision_sync.h
  SRCS
    process_group_decision_sync.cpp
  DEPS
    :dit_acceleration
    parallel_state
    glog::glog
    torch
)
