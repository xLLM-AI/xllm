# Copyright 2027 The xLLM Authors. Licensed under Apache-2.0.
set(verify_sources verify_inputs.cpp greedy_prefix_verify.asc)

if(PROJECT_NAME STREQUAL "xllm")
    find_package(ASC REQUIRED HINTS "$ENV{NPU_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    # CANN defaults ASCEND_COMPUTE_UNIT to ascend910b even on A5 hosts.
    set(verify_compute_units "$ENV{ASCEND_COMPUTE_UNIT}")
else()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(verify_compute_units "${ASCEND_COMPUTE_UNIT}")
endif()

if(NOT CMAKE_ASC_ARCHITECTURES)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
            "import sys; from xllm_kernel import Platform; print(Platform.get_ascendc_arch(*sys.argv[1:]))"
            ${verify_compute_units}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../../python"
        OUTPUT_VARIABLE CMAKE_ASC_ARCHITECTURES
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
endif()
enable_language(ASC)

# The native sampler calls the kernel directly without loading Python or registering a Torch operator.
if(PROJECT_NAME STREQUAL "xllm")
    include(cc_library)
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

find_package(Torch REQUIRED)
add_library(greedy_prefix_verify MODULE torch_adapter.cpp ${verify_sources})
target_compile_features(greedy_prefix_verify PRIVATE cxx_std_17)
target_compile_options(greedy_prefix_verify PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_include_directories(greedy_prefix_verify PRIVATE
    "${xllm_kernel_root}" "${TORCH_NPU_ROOT}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(greedy_prefix_verify PRIVATE "${TORCH_NPU_ROOT}/lib" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(greedy_prefix_verify PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime)
install(TARGETS greedy_prefix_verify LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
