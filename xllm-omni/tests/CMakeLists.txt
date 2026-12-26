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

cc_test(
  NAME
    xllm_omni_test
  CPU_ONLY
  SRCS
    api_service/video_service_test.cpp
    core/framework/batch/dit_batch_test.cpp
    core/framework/batch/dit_forward_input_builder_test.cpp
    core/framework/config/dit_config_test.cpp
    core/framework/model_loader/dit_model_loader_test.cpp
    core/framework/request/dit_media_sources_test.cpp
    core/framework/request/dit_request_params_test.cpp
    core/framework/request/dit_request_test.cpp
    core/framework/request/dit_tensor_sources_test.cpp
    core/scheduler/dit_scheduler_test.cpp
    core/transport/dit_packed_input_test.cpp
    core/transport/dit_protocol_test.cpp
    core/transport/dit_shared_memory_test.cpp
    core/transport/dit_transport_test.cpp
  DEPS
    ${omni_test_deps}
)

cc_test(
  NAME
    dit_worker_service_test
  SRCS
    core/distributed_runtime/dit_worker_service_test.cpp
  DEPS
    ${omni_test_deps}
)

file(GLOB omni_python_tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/test_*.py")
xllm_add_python_tests(${omni_python_tests})
