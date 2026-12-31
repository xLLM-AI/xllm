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

cc_library(
  NAME
    omni_model_policy
  TYPE
    OBJECT
  HDRS
    dit_model_policy.h
    dit_request_policy.h
    registry.h
  SRCS
    dit_model_policy.cpp
    dit_request_policy.cpp
    flux_policy.cpp
    flux2_policy.cpp
    minimax_h3_policy.cpp
    minimax_h3_image_policy.cpp
    qwen_image_edit_policy.cpp
    wan_i2v_policy.cpp
  DEPS
    :omni_sdk
    :omni_model_context
)
