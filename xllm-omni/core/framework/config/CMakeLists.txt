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
    omni_config
  TYPE
    OBJECT
  HDRS
    cache_dit_config.h
    cache_dit_options.h
    config_utils.h
    dit_kernel_config.h
    dit_model_config.h
    dit_parallel_config.h
    dit_vae_config.h
    dit_video_config.h
  SRCS
    cache_dit_config.cpp
    cache_dit_options.cpp
    config_utils.cpp
    dit_kernel_config.cpp
    dit_model_config.cpp
    dit_parallel_config.cpp
    dit_vae_config.cpp
    dit_video_config.cpp
  DEPS
    :omni_sdk
)
