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

file(GLOB omni_python_tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.py")
xllm_add_python_tests(${omni_python_tests} PACKAGE_TARGET omni_python)

option(XLLM_ENABLE_OMNI_SP_TESTS "Run Omni sequence parallel tests on four NPUs" OFF)
if(XLLM_ENABLE_OMNI_SP_TESTS)
  set(sp_test python_distributed_tests.qwen_image_edit_sp)
  add_custom_target(${sp_test})
  add_dependencies(python_tests ${sp_test})
  add_dependencies(${sp_test} xllm_export omni_python)
  add_test(NAME ${sp_test}
    COMMAND "${CMAKE_COMMAND}" -E env
      "PYTHONPATH=${PROJECT_SOURCE_DIR}:$<TARGET_FILE_DIR:xllm_export>/..:$ENV{PYTHONPATH}"
      "XLLM_EXPORT_PATH=$<TARGET_FILE:xllm_export>"
      "XLLM_TEST_NPU=1"
      "${Python3_EXECUTABLE}" -m torch.distributed.run --standalone --nproc_per_node=4
      -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/test_qwen_image_edit.py::test_edit_plus_sp_overlap")
  set_tests_properties(${sp_test} PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    LABELS "python_tests;distributed;npu"
    RUN_SERIAL TRUE
    TIMEOUT 600)
endif()
