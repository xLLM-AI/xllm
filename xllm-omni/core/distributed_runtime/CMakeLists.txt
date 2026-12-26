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

target_sources(xllm_omni_objects PRIVATE
  dit_collective_service.cpp
  dit_collective_service.h
  dit_engine.cpp
  dit_engine.h
  dit_master.cpp
  dit_master.h
  dit_worker_model_codec.cpp
  dit_worker_model_codec.h
  dit_worker_service.cpp
  dit_worker_service.h
)
