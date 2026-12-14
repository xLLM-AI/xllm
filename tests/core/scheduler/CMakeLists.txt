include(cc_test)

add_subdirectory(profile)

# Keep notifier synchronization tests independent of device initialization.
cc_test(
  NAME
    scheduler_notifier_test
  NO_NPU_RUNTIME
  SRCS
    scheduler_notifier_test.cpp
  DEPS
    GTest::gtest_main
)

set(_scheduler_test_deps
  :config
  :scheduler
  :scheduler_factory
  :disaggregation
  :xllm_server
  :block
  :kv_cache_manager
  GTest::gtest_main
  $<$<BOOL:${USE_NPU}>:nnopbase>
)

cc_test(
  NAME scheduler_test
  SRCS
    pd_scheduler_test.cpp
    scheduler_metrics_test.cpp
    continuous_scheduler_test.cpp
    scheduler_policy_test.cpp
    linear_prefix_admission_policy_test.cpp
  DEPS ${_scheduler_test_deps}
)

# Offline control-flow tests use host-only engine doubles.
cc_test(
  NAME offline_generation_test
  CPU_ONLY
  SRCS offline_generation_test.cpp
  DEPS ${_scheduler_test_deps}
)

foreach(test_target IN ITEMS scheduler_test offline_generation_test)
  target_link_libraries(${test_target}
    PUBLIC
    Python::Python
    $<$<BOOL:${USE_NPU}>:ascendcl>
    $<$<BOOL:${USE_NPU}>:hccl>
    $<$<BOOL:${USE_NPU}>:c_sec>)
endforeach()

# Reservation expiry is host-only and must not initialize the device runtime.
cc_test(
  NAME
    cancelled_pd_reservations_test
  CPU_ONLY
  SRCS
    cancelled_pd_reservations_test.cpp
  DEPS
    absl::hash
    GTest::gtest_main
)
