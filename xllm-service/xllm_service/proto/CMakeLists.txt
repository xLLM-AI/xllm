include(grpc_proto_library)
include(proto_library)

set(XLLM_PROTO_DIR "${XLLM_ROOT}/xllm/proto"
    CACHE PATH "Directory containing the paired xLLM public protobuf schemas")
set(XLLM_OMNI_PROTO_DIR "${XLLM_ROOT}/xllm-omni/proto"
    CACHE PATH "Directory containing the paired xLLM Omni protobuf schemas")
set(Protobuf_IMPORT_DIRS ${XLLM_PROTO_DIR} ${XLLM_OMNI_PROTO_DIR})

proto_library(
  NAME
    proto_rpc_service
  SRCS
    rpc_service.proto
)

proto_library(
  NAME
    proto_http_service
  SRCS
    http_service.proto
)

proto_library(
  NAME
    proto_xllm
  SRCS
    ${XLLM_PROTO_DIR}/anthropic.proto
    ${XLLM_PROTO_DIR}/chat.proto
    ${XLLM_PROTO_DIR}/common.proto
    ${XLLM_PROTO_DIR}/completion.proto
    ${XLLM_PROTO_DIR}/sample.proto
    ${XLLM_PROTO_DIR}/disagg_pd.proto
    ${XLLM_PROTO_DIR}/kv_cache.proto
    ${XLLM_PROTO_DIR}/model_memory_dist.proto
    ${XLLM_PROTO_DIR}/xllm_service.proto
    ${XLLM_PROTO_DIR}/embedding.proto
    ${XLLM_PROTO_DIR}/tensor.proto
    ${XLLM_PROTO_DIR}/multimodal.proto
    ${XLLM_OMNI_PROTO_DIR}/image_generation.proto
    ${XLLM_PROTO_DIR}/audio_transcription.proto
    ${XLLM_OMNI_PROTO_DIR}/cache_dit.proto
    ${XLLM_OMNI_PROTO_DIR}/video_generation.proto
    ${XLLM_PROTO_DIR}/rerank.proto
    ${XLLM_PROTO_DIR}/models.proto
)

# RPC structured output reuses the public ChatResponse wire schema.
target_link_libraries(proto_rpc_service PUBLIC proto_xllm)
