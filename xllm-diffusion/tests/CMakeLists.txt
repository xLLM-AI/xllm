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

include(GoogleTest)

function(diffusion_test name)
  cmake_parse_arguments(TEST "NPU" "" "SRCS;DEPS" ${ARGN})
  add_executable(${name} ${TEST_SRCS})
  target_link_libraries(${name} PRIVATE ${TEST_DEPS} GTest::gtest_main)
  add_dependencies(all_tests ${name})
  set(properties TIMEOUT 120)
  if(USE_NPU)
    list(APPEND properties ENVIRONMENT "LD_PRELOAD=libtcmalloc.so.4")
  endif()
  if(TEST_NPU)
    list(APPEND properties LABELS npu RESOURCE_LOCK npu)
  else()
    list(APPEND properties LABELS cpu)
  endif()
  gtest_discover_tests(${name} TEST_PREFIX "${name}."
    DISCOVERY_MODE PRE_TEST PROPERTIES ${properties})
endfunction()

diffusion_test(dit_batch_test
  SRCS batch/dit_batch_test.cpp
  DEPS diffusion_batch)
diffusion_test(dit_forward_input_factory_test
  SRCS batch/dit_forward_input_factory_test.cpp
  DEPS diffusion_batch)
diffusion_test(dit_model_boundary_test
  SRCS model_loader/dit_model_boundary_test.cpp
  DEPS diffusion_model_loader)
foreach(name dit_media_sources_test dit_tensor_sources_test dit_request_params_test dit_request_test)
  diffusion_test(${name} SRCS request/${name}.cpp DEPS diffusion_request)
endforeach()
diffusion_test(dit_scheduler_test
  SRCS scheduler/dit_scheduler_test.cpp
  DEPS diffusion_server)
diffusion_test(dit_transport_test
  SRCS transport/dit_transport_test.cpp transport/dit_protocol_test.cpp
       transport/dit_packed_input_test.cpp transport/dit_shared_memory_test.cpp
  DEPS diffusion_transport)
if(USE_NPU)
  diffusion_test(dit_worker_service_test NPU
    SRCS transport/dit_worker_service_test.cpp
    DEPS diffusion_application)
  add_subdirectory(python)
endif()
