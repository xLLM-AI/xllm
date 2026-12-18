include(cc_library)

cc_library(
  NAME 
    multimodal
  HDRS
    download_headers.h
    image_decode_limits.h
    mm_batch_data.h
    mm_codec.h
    mm_data.h
    mm_data_item.h
    mm_visitor.h
    embedding_output.h
    mm_embedding_handler.h
    mm_handler.h
    mm_input.h
    mm_item_state.h
    mm_type.h
    multimodal_utils.h
  SRCS
    download_headers.cpp
    mm_batch_data.cpp
    mm_codec.cpp
    mm_data.cpp
    mm_data_item.cpp
    mm_visitor.cpp
    mm_embedding_handler.cpp
    mm_handler.cpp
    mm_input.cpp
    mm_type.cpp
    multimodal_utils.cpp
  DEPS
    :content_hash
    :config
    common
    util
    encoder_cache
    :parallel_state
    glog::glog
    OpenSSL::Crypto
    absl::strings
    absl::time
    proto::xllm_proto
    torch
    ${OpenCV_LIBS}
    ${FFMPEG_LIBRARIES}
)

cc_library(
  NAME
    mposition
  HDRS
    mposition.h
  SRCS
    mposition.cpp
  DEPS
    :model
    :multimodal
    :common
    torch
)

# Content identities are shared without depending on the multimodal handler graph.
cc_library(
  NAME
    content_hash
  HDRS
    content_hash.h
  SRCS
    content_hash.cpp
  DEPS
    :config
    :util
    torch
)

add_executable(xllm_image_decode_worker image_decode_worker.cpp)
# Keep the CPU worker independent of directory-wide accelerator libraries.
set_property(TARGET xllm_image_decode_worker PROPERTY LINK_LIBRARIES "")
target_include_directories(xllm_image_decode_worker PRIVATE ${PROJECT_SOURCE_DIR}/xllm)
target_link_libraries(xllm_image_decode_worker PRIVATE opencv_imgcodecs opencv_imgproc)
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set_target_properties(xllm_image_decode_worker PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/xllm")
endif()
add_dependencies(multimodal xllm_image_decode_worker)
target_compile_definitions(multimodal PRIVATE
  XLLM_IMAGE_DECODE_WORKER_BUILD_PATH="$<TARGET_FILE:xllm_image_decode_worker>")
install(TARGETS xllm_image_decode_worker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
