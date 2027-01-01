# Copyright 2027 The xLLM Authors. Licensed under Apache-2.0.
set(verify_sources verify_inputs.cpp greedy_prefix_verify.asc)

# The native sampler calls the kernel directly without loading Python or registering a Torch operator.
if(PROJECT_NAME STREQUAL "xllm")
    include(cc_library)
    find_package(ASC REQUIRED HINTS "$ENV{NPU_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    enable_language(ASC)
    set(cann_lib "$ENV{NPU_HOME_PATH}/lib64")
    cc_library(
        NAME greedy_prefix_verify
        SRCS native_adapter.cpp ${verify_sources}
        INCLUDES "${PROJECT_SOURCE_DIR}/xllm-kernel"
        DEPS
            torch torch_npu glog::glog
            "${cann_lib}/libascendc_runtime.a"
            "${cann_lib}/libascendcl.so"
            "${cann_lib}/libruntime.so"
            "${cann_lib}/libc_sec.so"
            "${cann_lib}/libprofapi.so"
            "${cann_lib}/libmmpa.so"
            unified_dlog
    )
    set_target_properties(greedy_prefix_verify PROPERTIES POSITION_INDEPENDENT_CODE ON)
    return()
endif()

enable_language(ASC)
find_package(Torch REQUIRED)

if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    set(verify_arch dav-3510)
else()
    set(verify_arch dav-2201)
endif()

set_source_files_properties(greedy_prefix_verify.asc PROPERTIES COMPILE_OPTIONS "--npu-arch=${verify_arch}")
add_library(greedy_prefix_verify MODULE torch_adapter.cpp ${verify_sources})
target_compile_features(greedy_prefix_verify PRIVATE cxx_std_17)
target_compile_options(greedy_prefix_verify PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_include_directories(greedy_prefix_verify PRIVATE
    "${xllm_kernel_root}" "${TORCH_NPU_ROOT}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(greedy_prefix_verify PRIVATE "${TORCH_NPU_ROOT}/lib" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(greedy_prefix_verify PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime)
install(TARGETS greedy_prefix_verify LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
