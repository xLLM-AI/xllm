include(proto_library)

set(xllm_proto_sources
  tensor.proto
  common.proto
  completion.proto
  sample.proto
  chat.proto
  multimodal.proto
  embedding.proto
  rerank.proto
  models.proto
  worker.proto
  kv_cache.proto
  model_execution.proto
  disagg_pd.proto
  http.proto
  xllm_service.proto
  xservice.proto
  audio_transcription.proto
  mooncake_transfer_engine.proto
  anthropic.proto
  model_memory_dist.proto
)

proto_library(
  NAME
    xllm_proto
  SRCS
    ${xllm_proto_sources}
)

install(FILES ${xllm_proto_sources}
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/xllm/proto COMPONENT native_sdk)
xllm_install_proto_headers(xllm_proto xllm/proto)

add_subdirectory(lmcache)
xllm_install_proto_headers(lmcache_rpc xllm/proto/lmcache/lmcache)
