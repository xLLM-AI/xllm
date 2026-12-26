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

# Executables linked with the backend objects can mask missing host exports.
# Exercise the actual dynamic loader and flag registration before NPU startup.
add_dependencies(all_tests xllm_omni)
add_test(NAME omni_server_load COMMAND $<TARGET_FILE:xllm> --help)
set_tests_properties(omni_server_load PROPERTIES
  PASS_REGULAR_EXPRESSION "--dit_video_encoder_device"
  ENVIRONMENT "LD_PRELOAD=libtcmalloc.so.4"
  LABELS cpu)

set(omni_test_deps
  xllm_omni_objects
  :api_service
  :master
  :distributed_runtime
  :xllm_server
  :model_loader
  :parallel_config_validation
  GTest::gtest_main
  Python::Python
  torch_npu
  torch_python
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
