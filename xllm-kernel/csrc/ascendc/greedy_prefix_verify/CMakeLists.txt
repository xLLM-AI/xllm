# Copyright 2027 The xLLM Authors. Licensed under Apache-2.0.
enable_language(ASC)
find_package(Torch REQUIRED)

if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    set(verify_arch dav-3510)
else()
    set(verify_arch dav-2201)
endif()

set_source_files_properties(greedy_prefix_verify.asc PROPERTIES COMPILE_OPTIONS "--npu-arch=${verify_arch}")
add_library(greedy_prefix_verify MODULE torch_adapter.cpp verify_inputs.cpp greedy_prefix_verify.asc)
target_compile_features(greedy_prefix_verify PRIVATE cxx_std_17)
target_compile_options(greedy_prefix_verify PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_include_directories(greedy_prefix_verify PRIVATE
    "${xllm_kernel_root}" "${TORCH_NPU_ROOT}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(greedy_prefix_verify PRIVATE "${TORCH_NPU_ROOT}/lib" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(greedy_prefix_verify PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime)
install(TARGETS greedy_prefix_verify LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
