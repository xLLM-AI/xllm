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
    omni_parallel_state
  TYPE
    OBJECT
  HDRS
    dit_parallel_args.h
    minimax_h3_ref2va_topology.h
  SRCS
    dit_parallel_args.cpp
  DEPS
    :omni_sdk
)
