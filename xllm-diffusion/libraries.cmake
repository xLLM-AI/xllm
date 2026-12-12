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

# Both executables, out-of-tree model extensions and the tests consume the
# same model headers and the runtime ABI exported by XLLM::core.
add_library(diffusion_model INTERFACE)
add_library(XLLMDiffusion::model ALIAS diffusion_model)
set_target_properties(diffusion_model PROPERTIES EXPORT_NAME model)
target_include_directories(diffusion_model INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
  "$<INSTALL_INTERFACE:include>")
target_link_libraries(diffusion_model INTERFACE XLLM::core)

add_library(diffusion_config STATIC
  config/cache_dit_config.cpp
  config/dit_config.cpp)
target_link_libraries(diffusion_config PUBLIC diffusion_model)

add_library(diffusion_model_loader STATIC
  model_context/dit_model_context.cpp
  model_loader/dit_model_loader.cpp
  models/dit_model_registry.cpp)
target_link_libraries(diffusion_model_loader PUBLIC diffusion_config)

add_library(diffusion_request STATIC
  request/dit_input_sources.cpp
  request/dit_request.cpp
  request/dit_request_output.cpp
  request/dit_request_params.cpp
  request/dit_request_state.cpp
  request/dit_source_decoder.cpp)
target_link_libraries(diffusion_request PUBLIC diffusion_config)

add_library(diffusion_batch STATIC
  batch/dit_batch.cpp
  batch/dit_batch_factory.cpp
  batch/dit_forward_input_builder.cpp
  batch/dit_forward_input_factory.cpp)
target_link_libraries(diffusion_batch PUBLIC diffusion_request)

add_library(diffusion_transport STATIC
  distributed_runtime/dit_worker_model_codec.cpp
  runtime/dit_forward_params.cpp
  transport/dit_packed_codec.cpp
  transport/dit_worker_transport.cpp)
target_link_libraries(diffusion_transport PUBLIC diffusion_request)

add_library(diffusion_models STATIC
  models/dit_model_policy.cpp
  models/layers/ada_layer_norm.cpp
  models/model_factory.cpp
  models/py_dit_model.cpp
  models/utils/lanczos_resample.cpp
  $<$<BOOL:${USE_NPU}>:models/utils/dit_block_weight_manager.cpp>)
target_link_libraries(diffusion_models PUBLIC diffusion_model_loader diffusion_request)

add_library(diffusion_application STATIC
  distributed_runtime/dit_worker_service.cpp
  parallel_state/dit_collective_communicator.cpp
  parallel_state/dit_mapping.cpp
  runtime/dit_application.cpp
  runtime/dit_executor.cpp
  runtime/dit_worker_impl.cpp)
target_link_libraries(diffusion_application PUBLIC diffusion_models diffusion_transport)

# Worker processes do not need the server, scheduler or HTTP handlers.
add_library(diffusion_server STATIC
  api_service/audio_generation_service_impl.cpp
  api_service/dit_api_service.cpp
  api_service/image_generation_service_impl.cpp
  api_service/video_generation_service_impl.cpp
  distributed_runtime/dit_engine.cpp
  distributed_runtime/dit_master.cpp
  scheduler/dit_scheduler.cpp
  scheduler/dit_scheduler_factory.cpp)
target_link_libraries(diffusion_server PUBLIC diffusion_application diffusion_batch)
