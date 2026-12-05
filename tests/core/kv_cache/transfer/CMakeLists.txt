include(cc_test)

cc_test(
  NAME
    host_store_writer_test
  CPU_ONLY
  SRCS
    host_store_writer_test.cpp
  DEPS
    :host_store_writer
    GTest::gtest_main
)

cc_test(
  NAME
    host_kv_transfer_test
  CPU_ONLY
  SRCS
    host_transfer/transfer_test.cpp
  DEPS
    :kv_transfer
    GTest::gtest_main
)

cc_test(
  NAME
    push_route_test
  CPU_ONLY
  SRCS
    push_route_test.cpp
  DEPS
    :push_route
    GTest::gtest_main
)

cc_test(
  NAME
    pd_topology_guard_test
  CPU_ONLY
  SRCS
    pd_topology_guard_test.cpp
  DEPS
    :pd_topology_guard
    GTest::gtest_main
)

cc_test(
  NAME
    kv_transfer_completion_test
  CPU_ONLY
  SRCS
    kv_transfer_completion_test.cpp
  DEPS
    :kv_transfer_completion
    :parallel_state
    :platform
    torch
    GTest::gtest_main
)

cc_test(
  NAME
    reshard_planner_test
  CPU_ONLY
  SRCS
    reshard_planner_test.cpp
  DEPS
    :reshard_planner
    GTest::gtest_main
)

if(USE_MLU)
cc_test(
  NAME
    compact_load_test
  SRCS
    host_transfer/compact_load_test.cpp
  DEPS
    :kv_transfer
    GTest::gtest_main
)

cc_test(
  NAME
    compact_offload_test
  SRCS
    host_transfer/compact_offload_test.cpp
  DEPS
    :kv_transfer
    GTest::gtest_main
)

endif()

if(USE_NPU OR USE_MLU)
cc_test(
  NAME
    kv_cache_store_test
  CPU_ONLY
  SRCS
    kv_cache_store_test.cpp
  DEPS
    :kv_transfer
    GTest::gtest_main
)

cc_test(
  NAME
    basic_host_kv_transfer_test
  SRCS
    host_transfer/basic_transfer_test.cpp
  DEPS
    :kv_transfer
    GTest::gtest_main
)

cc_test(
  NAME
    hierarchy_kv_transfer_test
  SRCS
    hierarchy_kv_transfer_test.cpp
  DEPS
    :kv_transfer
    :kv_cache_manager
    GTest::gtest_main
)
if(USE_NPU)
  cc_test(
    NAME
      vmm_hierarchy_kv_transfer_test
    SRCS
      vmm_hierarchy_kv_transfer_test.cpp
    DEPS
      :kv_transfer
      :vmm_kv_cache_storage
      GTest::gtest_main
  )
  set_tests_properties(
    VmmHierarchyKVTransferTest.RestoresVirtualKVAfterSourcePagesAreUnmapped
    VmmHierarchyKVTransferTest.RestoresVirtualMLAAndIndexAfterSourcePagesAreUnmapped
    PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE
  )
endif()
endif()

if(USE_NPU OR USE_MLU)
cc_test(
  DISCOVER_TESTS
  NAME
    mooncake_kv_transfer_test
  SRCS
    mooncake_kv_transfer_test.cpp
  DEPS
    :kv_transfer
    :xllm_server
    GTest::gtest_main
)
if(USE_NPU)
  # The controller and peer must inherit port isolation before runtime startup.
    set(_mooncake_properties_file
      "${CMAKE_CURRENT_BINARY_DIR}/mooncake-npu-properties.cmake")
    file(GENERATE OUTPUT "${_mooncake_properties_file}" CONTENT [[
set_tests_properties(
  MooncakeKVTransferDefaultTest.NpuLinearIndexerScalePushAndPullRoundTrip
  PROPERTIES RUN_SERIAL TRUE
             ENVIRONMENT "HCCL_NPU_SOCKET_PORT_RANGE=auto"
)
]])
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
      "${_mooncake_properties_file}")
endif()
endif()

cc_test(
  NAME
    pd_cache_transfer_test
  CPU_ONLY
  SRCS
    pd_cache_transfer_test.cpp
  DEPS
    :pd_cache_transfer
    :kv_cache_block
    :request
    GTest::gtest_main
)
target_link_libraries(pd_cache_transfer_test
                      PRIVATE
                      Python::Python
                      $<$<BOOL:${USE_MLU}>:torch_mlu>)
