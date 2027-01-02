# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(cc_test)

# Older builds left libxllm_omni.so next to the test executables.
list(PREPEND CMAKE_BUILD_RPATH "$<TARGET_FILE_DIR:xllm_omni>")

# CMake-only tests run without a wheel. Stage the same Python package next
# to the native library so that imports cannot pick up another installation.
add_custom_target(omni_python
  COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_CURRENT_BINARY_DIR}/.."
          --component omni_python --prefix "$<TARGET_FILE_DIR:xllm_omni>"
  VERBATIM)
add_dependencies(xllm_omni omni_python)

# Exercise the same public launcher with and without a diffusion checkpoint.
add_dependencies(all_tests xllm_omni)
set(omni_test_model "${CMAKE_CURRENT_BINARY_DIR}/wan")
file(MAKE_DIRECTORY "${omni_test_model}")
file(WRITE "${omni_test_model}/model_index.json" [[{"_class_name":"WanImageToVideoPipeline"}]])
add_test(NAME diffusion_model_help
  COMMAND "${Python3_EXECUTABLE}" -m xllm serve "${omni_test_model}" --help)
add_test(NAME language_model_help COMMAND "${Python3_EXECUTABLE}" -m xllm serve --help)
set_tests_properties(diffusion_model_help language_model_help PROPERTIES
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  ENVIRONMENT "LD_PRELOAD=libtcmalloc.so.4;PYTHONPATH=$<TARGET_FILE_DIR:xllm>/.."
  FAIL_REGULAR_EXPRESSION "Traceback"
  LABELS cpu)
set_tests_properties(diffusion_model_help PROPERTIES
  PASS_REGULAR_EXPRESSION "--dit_video_encoder_device")
set_tests_properties(language_model_help PROPERTIES
  PASS_REGULAR_EXPRESSION "--model_impl"
  FAIL_REGULAR_EXPRESSION "--tp_size;--dit_video_encoder_device;Traceback")

set(omni_test_deps
  :xllm_omni
  XLLM::core
  :omni_sdk
  GTest::gtest_main
  torch_npu
  ascendcl
  hccl
  c_sec
  nnopbase
)

# cc_test discovers all CPU cases at configure time. Collect their absolute
# paths here so the suites share one executable and one set of host libraries.
function(omni_cpu_test_sources)
  list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
  set_property(DIRECTORY "${CMAKE_CURRENT_FUNCTION_LIST_DIR}" APPEND
    PROPERTY OMNI_CPU_TEST_SOURCES ${ARGN})
endfunction()

add_subdirectory(api_service)
add_subdirectory(core)
add_subdirectory(python)

get_directory_property(omni_cpu_sources OMNI_CPU_TEST_SOURCES)
cc_test(
  NAME
    xllm_omni_test
  CPU_ONLY
  SRCS
    ${omni_cpu_sources}
  DEPS
    ${omni_test_deps}
)
