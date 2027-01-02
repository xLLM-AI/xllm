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
    omni_api_service
  TYPE
    OBJECT
  HDRS
    dit_api_service.h
    generation_service.h
    image_request_adapter.h
    image_service.h
    video_jobs_service.h
    video_request_adapter.h
  SRCS
    dit_api_service.cpp
    generation_service.cpp
    image_request_adapter.cpp
    image_service.cpp
    video_jobs_service.cpp
    video_request_adapter.cpp
  DEPS
    :omni_sdk
)
