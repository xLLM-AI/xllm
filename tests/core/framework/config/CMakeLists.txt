include(cc_test)

cc_test(
  NAME
    native_fp8_config_test
  CPU_ONLY
  SRCS
    native_fp8_config_test.cpp
  DEPS
    :config
    :util
    GTest::gtest_main
)

cc_test(
  NAME
    config_json_test
  CPU_ONLY
  SRCS
    config_json_test.cpp
  DATA
    config_test.json
  DEPS
    :config
    :util
    GTest::gtest_main
)

# Isolate real gflags parsing from config_json_test's legacy FLAGS_ writeback.
cc_test(
  NAME
    scheduler_config_input_test
  CPU_ONLY
  SRCS
    scheduler_config_input_test.cpp
  DEPS
    :config
    :util
    GTest::gtest_main
)

# Keep EPLB argv parsing isolated from legacy global flag writeback.
cc_test(
  NAME
    eplb_config_input_test
  CPU_ONLY
  SRCS
    eplb_config_input_test.cpp
  DEPS
    :config
    :util
    GTest::gtest_main
)

if(USE_NPU)
  # This validates configuration only and never initializes a device runtime.
  cc_test(
    NAME
      shared_kv_cache_config_test
    CPU_ONLY
    SRCS
      shared_kv_cache_config_test.cpp
    DEPS
      :kv_cache_store_config_validation
      GTest::gtest_main
  )
endif()
