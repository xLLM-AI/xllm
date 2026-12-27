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

# Import shared tensor, HTTP and execution types from the host SDK. The
# backend owns all diffusion descriptors, including the internal worker RPCs.
set(omni_schemas
  cache_dit.proto
  dit.proto
  image_generation.proto
  video_generation.proto
  xllm_omni_service.proto
)
set(omni_proto_include "${CMAKE_CURRENT_BINARY_DIR}/include")
set(omni_proto_output "${omni_proto_include}/xllm-omni/proto")
file(MAKE_DIRECTORY "${omni_proto_output}")
protobuf_generate(
  LANGUAGE cpp
  OUT_VAR omni_generated
  PROTOC_OUT_DIR "${omni_proto_output}"
  APPEND_PATH
  IMPORT_DIRS "${XLLMNative_PROTO_DIR}"
  PROTOS ${omni_schemas}
)
cc_library(
  NAME
    omni_proto
  TYPE
    OBJECT
  SRCS
    ${omni_generated}
  INCLUDES
    "${omni_proto_include}"
  DEPS
    XLLM::native_extension
)
if(TARGET xllm)
  add_dependencies(omni_proto xllm)
endif()

list(FILTER omni_generated INCLUDE REGEX "[.]pb[.]h$")
install(FILES ${omni_schemas} ${omni_generated}
  DESTINATION include/xllm-omni/proto COMPONENT omni)
