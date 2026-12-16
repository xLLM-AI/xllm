# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
enable_language(ASC)
set_source_files_properties(situ_quant.asc PROPERTIES LANGUAGE ASC COMPILE_OPTIONS --npu-arch=dav-2201)
add_library(situ_quant MODULE situ_quant.asc)
set_target_properties(situ_quant PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(situ_quant PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(situ_quant PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(situ_quant PRIVATE ascendc_runtime ascendcl runtime)
install(TARGETS situ_quant LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
