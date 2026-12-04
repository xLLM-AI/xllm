# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
enable_language(ASC)
find_package(Torch REQUIRED)

set_source_files_properties(fabric_block_copy.asc PROPERTIES LANGUAGE ASC COMPILE_OPTIONS --npu-arch=dav-2201)
add_library(fabric_block_copy MODULE torch_adapter.cpp block_transfer.cpp fabric_block_copy.asc)
target_compile_features(fabric_block_copy PRIVATE cxx_std_17)
target_include_directories(fabric_block_copy PRIVATE "${TORCH_NPU_ROOT}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(fabric_block_copy PRIVATE "${TORCH_NPU_ROOT}/lib" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(fabric_block_copy PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime)
install(TARGETS fabric_block_copy LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
