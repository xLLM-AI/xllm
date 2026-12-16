# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
enable_language(ASC)
find_package(Torch REQUIRED)

get_filename_component(module "${CMAKE_CURRENT_SOURCE_DIR}" NAME)
set_source_files_properties(${module}.asc PROPERTIES LANGUAGE ASC COMPILE_OPTIONS --npu-arch=dav-2201)
add_library(${module} MODULE torch_adapter.cpp ${module}.asc)
target_compile_features(${module} PRIVATE cxx_std_17)
target_include_directories(${module} PRIVATE "${TORCH_NPU_ROOT}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(${module} PRIVATE "${TORCH_NPU_ROOT}/lib" "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(${module} PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime)
install(TARGETS ${module} LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
