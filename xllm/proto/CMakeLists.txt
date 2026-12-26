include(proto_library)

# The public API and worker services import both schema sets. Generate their
# descriptors together, before compiling either the host or the backend.
add_subdirectory("${PROJECT_SOURCE_DIR}/xllm-omni/proto"
                 "${PROJECT_BINARY_DIR}/xllm-omni/proto")

proto_library(
  NAME
    xllm_proto
  SRCS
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
    xllm_service.proto
    xservice.proto
    audio_transcription.proto
    mooncake_transfer_engine.proto
    anthropic.proto
    model_memory_dist.proto
    ${omni_proto_sources}
)

add_subdirectory(lmcache)
