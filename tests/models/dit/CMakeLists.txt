include(cc_binary)

add_subdirectory(utils)

option(XLLM_ENABLE_TORCH_NPU_210_POST7_COMPAT
       "Link compatibility shims for torch_npu 2.10.0.post7"
       OFF)
set(XLLM_EVAL_BRPC_LIB "" CACHE FILEPATH
    "Optional explicit libbrpc.a path matching the vcpkg bvar headers")

set(MINIMAX_H3_EVAL_SRCS minimax_h3_vbench50_eval.cpp)
if(USE_NPU AND XLLM_ENABLE_TORCH_NPU_210_POST7_COMPAT)
  list(APPEND MINIMAX_H3_EVAL_SRCS torch_npu_210_post7_compat.cpp)
endif()

cc_binary(
  NAME
    minimax_h3_vbench50_eval
  SRCS
    ${MINIMAX_H3_EVAL_SRCS}
  DEPS
    :models
    :model_loader
    :model_context
    :parallel_state
    :dit_cache
    :config
    :platform
    :util
    $<$<BOOL:${USE_NPU}>:npu_startup>
    gflags::gflags
    glog::glog
    nlohmann_json::nlohmann_json
    torch_python
    Python::Python
)

set_target_properties(minimax_h3_vbench50_eval PROPERTIES EXCLUDE_FROM_ALL TRUE)

if(USE_NPU)
  include(npu_runtime)
  xllm_configure_npu_runtime(minimax_h3_vbench50_eval)
endif()

set(_minimax_h3_eval_brpc brpc)
if(XLLM_EVAL_BRPC_LIB AND EXISTS "${XLLM_EVAL_BRPC_LIB}")
  set(_minimax_h3_eval_brpc "${XLLM_EVAL_BRPC_LIB}")
elseif(DEFINED VCPKG_INSTALLED_DIR AND DEFINED VCPKG_TARGET_TRIPLET AND
       EXISTS "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/lib/libbrpc.a")
  set(_minimax_h3_eval_brpc
      "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/lib/libbrpc.a")
endif()

target_link_libraries(minimax_h3_vbench50_eval PRIVATE
  glog::glog
  leveldb::leveldb
  protobuf::libprotobuf
  ${OpenCV_LIBS}
  ${FFMPEG_LIBRARIES}
)
if(_minimax_h3_eval_brpc STREQUAL "brpc")
  add_dependencies(minimax_h3_vbench50_eval brpc-static)
endif()

if(USE_NPU)
  target_link_libraries(minimax_h3_vbench50_eval PUBLIC
    torch_npu
    torch_python
    Python::Python
    ascendcl
    atb_customize
    unified_dlog
    hccl
    c_sec
    nnopbase
    ms_tools_ext
  )
endif()

target_link_libraries(minimax_h3_vbench50_eval PRIVATE
  "-Wl,--start-group"
  common
  platform
  "${_minimax_h3_eval_brpc}"
  $<$<BOOL:${USE_NPU}>:torch_npu>
  "-Wl,--end-group"
)
