# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0.

include(cc_test)

# Check the initial set of shared libraries in a fresh process, before ACL.
if(USE_NPU AND STORE_USE_ETCD)
  cc_test(
    NAME
      mooncake_etcd_loader_test
    CPU_ONLY
    SRCS
      mooncake_etcd_loader_test.cpp
    DEPS
      mooncake_store
      ${CMAKE_DL_LIBS}
      GTest::gtest_main
  )
endif()

cc_test(
  NAME
    mooncake_transfer_engine_test
  SRCS
    mooncake_transfer_engine_test.cpp
  DEPS
    :mooncake_transfer_engine
    GTest::gtest_main
)
