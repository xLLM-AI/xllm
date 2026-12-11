include(cc_test)

cc_test(
  NO_NPU_RUNTIME
  NAME runtime_options_test
  SRCS options_test.cpp
  DEPS :runtime GTest::gtest_main
)

cc_test(
  NO_NPU_RUNTIME
  NAME executor_impl_factory_test
  SRCS executor_impl_factory_test.cpp
  DEPS :runtime GTest::gtest_main
)

cc_test(
  NO_NPU_RUNTIME
  NAME vlm_executor_impl_test
  SRCS vlm_executor_impl_test.cpp
  DEPS :runtime GTest::gtest_main
)

cc_test(
  NO_NPU_RUNTIME
  NAME graph_execution_input_test
  SRCS graph_execution_input_test.cpp
  DEPS :model :runtime GTest::gtest_main
)

cc_test(
  NAME
    acl_graph_bucket_policy_test
  CPU_ONLY
  SRCS
    acl_graph_bucket_policy_test.cpp
  DEPS
    :decode_graph_bucket
    GTest::gtest_main
)

if(USE_NPU)
  cc_test(
    NAME worker_shutdown_test
    SRCS worker_shutdown_test.cpp
    DEPS :runtime GTest::gtest_main
  )
  target_link_libraries(worker_shutdown_test PRIVATE nnopbase)
  target_link_options(worker_shutdown_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME py_executor_kv_load_test
    SRCS py_executor_kv_load_test.cpp
    DEPS :runtime GTest::gtest_main
  )
  target_link_libraries(py_executor_kv_load_test PRIVATE nnopbase)
  target_link_options(py_executor_kv_load_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME
      worker_memory_resources_test
    SRCS
      worker_memory_resources_test.cpp
    DEPS
      :worker_memory_resources
      :config
      GTest::gtest_main
      glog::glog
  )
  # Isolate runtime initialization and the device-0 page pool from other cases.
  set_tests_properties(
    WorkerMemoryResourcesTest.KvShortageLeavesEveryLayerUnmapped
    WorkerMemoryResourcesTest.CommittedMappingRemainsReversibleUntilRetired
    WorkerMemoryResourcesTest.AbortBeforePrepareBlocksDelayedRpc
    WorkerMemoryResourcesTest.ExistingMappingsAreNeverOwnedByRollback
    WorkerMemoryResourcesTest.LateAbortCannotTouchNewerMappings
    WorkerMemoryResourcesTest.FailedPrepareDoesNotRetainPhysicalPages
    WorkerMemoryResourcesTest.LateAbortPreservesNormallyRemappedKvPages
    WorkerMemoryResourcesTest.LateAbortPreservesReusedWeightModelName
    WorkerMemoryResourcesTest.ExecutionHeadroomNeverShrinksAcrossProfiles
    WorkerMemoryResourcesTest.WeightPrepareRollbackReleasesOnlyFreshPages
    WorkerMemoryResourcesTest.WeightAbortPreventsDelayedAllocation
    WorkerMemoryResourcesTest.WeightShortageIsAnAtomicRejection
    PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE
  )

  cc_test(
    NAME schedule_overlap_test
    SRCS schedule_overlap_test.cpp
    DEPS :runtime GTest::gtest_main
  )
  target_link_libraries(schedule_overlap_test PRIVATE nnopbase)
  target_link_options(schedule_overlap_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME worker_forward_completion_test
    SRCS worker_forward_completion_test.cpp
    DEPS :runtime GTest::gtest_main
  )
  target_link_libraries(worker_forward_completion_test PRIVATE nnopbase)
  target_link_options(worker_forward_completion_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME
      npu_linear_state_lifecycle_test
    SRCS
      npu_linear_state_lifecycle_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
  )
  target_link_libraries(npu_linear_state_lifecycle_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(npu_linear_state_lifecycle_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME
      acl_graph_executor_test
    SRCS
      acl_graph_executor_test.cpp
    DEPS
      :xllm_server
      :runtime
      :model_loader
      :batch
      :block
      :model
      :models
      :sampler
      :kv_cache
      GTest::gtest_main
      torch_npu
      atb_customize
  )
  target_link_libraries(acl_graph_executor_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(acl_graph_executor_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME
      acl_graph_task_update_test
    SRCS
      acl_graph_task_update_test.cpp
    DEPS
      :xllm_server
      :runtime
      :model_loader
      :batch
      :block
      :model
      :models
      :sampler
      :kv_cache
      GTest::gtest_main
      torch_npu
      atb_customize
  )
  target_link_libraries(acl_graph_task_update_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(acl_graph_task_update_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  # This case captures and replays six ACL graphs on NPU 0. Running it
  # alongside hundreds of torch_npu test processes can stall graph cleanup.
  set_tests_properties(
    AclGraphTaskUpdateTest.SpecVerifyReplayWithAndWithoutFia
    PROPERTIES RUN_SERIAL TRUE)
endif()

cc_test(
  NAME
    schedule_overlap_state_test
  SRCS
    schedule_overlap_state_test.cpp
  DEPS
    :runtime
    GTest::gtest_main
)

cc_test(
  NAME
    decode_input_placeholders_test
  CPU_ONLY
  SRCS
    decode_input_placeholders_test.cpp
  DEPS
    torch
    glog::glog
    GTest::gtest_main
)

if(USE_NPU OR USE_MLU)
  cc_test(
    NAME
      worker_hierarchy_kv_transfer_test
    SRCS
      worker_hierarchy_kv_transfer_test.cpp
    DEPS
      :runtime
      :kv_cache
      :platform
      GTest::gtest_main
  )
endif()

if(USE_MLU)
  cc_test(
    NAME
      mlu_graph_executor_test
    SRCS
      mlu_graph_executor_test.cpp
      mlu_linear_state_restore_worker_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
      torch_mlu
  )
endif()

if(USE_NPU OR USE_MLU)
  cc_test(
    NAME
      eplb_worker_options_test
    SRCS
      eplb_worker_options_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
  )
  cc_test(
    NAME
      mtp_host_offload_test
    SRCS
      mtp_host_offload_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
  )
  if(USE_MLU)
    target_link_libraries(eplb_worker_options_test PRIVATE torch_mlu)
    target_link_libraries(mtp_host_offload_test PRIVATE torch_mlu)
  endif()
endif()

if(USE_CUDA)
  cc_test(
    NAME
      cuda_graph_executor_test
    SRCS
      cuda_graph_executor_test.cpp
    DEPS
      :config
      :runtime
      :cuda_layers
      :batch
      :block
      :kv_cache
      :kernels
      GTest::gtest_main
      torch
  )
endif()

if(USE_DCU)
  cc_test(
    NAME
      dcu_graph_executor_test
    SRCS
      dcu_graph_executor_test.cpp
    DEPS
      :runtime
      :batch
      :block
      :kv_cache
      :kernels
      GTest::gtest_main
      torch
      hip::host
  )
endif()

cc_test(
  NAME dspark_sampler_test
  CPU_ONLY
  SRCS dspark_sampler_test.cpp
  DEPS :speculative GTest::gtest_main
)
target_link_options(dspark_sampler_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")
