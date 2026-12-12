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

file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.py")
foreach(test_source IN LISTS test_sources)
  get_filename_component(test_name "${test_source}" NAME_WE)
  add_test(NAME python.${test_name}
    COMMAND "${Python_EXECUTABLE}" -m pytest -q "${test_source}")
  set_tests_properties(python.${test_name} PROPERTIES
    LABELS python_tests RESOURCE_LOCK npu)
endforeach()
