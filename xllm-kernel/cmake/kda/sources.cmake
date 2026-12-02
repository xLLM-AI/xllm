# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

set(kda_third_party "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/flash-linear-attention-npu")
if(NOT EXISTS "${kda_third_party}/fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd.cpp")
    message(FATAL_ERROR "KDA needs the pinned FLA sources. "
        "In a Git checkout run git submodule update --init xllm-kernel/third_party/flash-linear-attention-npu.")
endif()
set(kda_adapter "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/kda")
set(kda_root "${CMAKE_CURRENT_BINARY_DIR}/kda")
set(kda_source "${kda_root}/csrc/ascendc")
# CANN uses one source base for every operator in a package.
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/" DESTINATION "${kda_source}"
    PATTERN "CMakeLists.txt" EXCLUDE PATTERN "*.cmake" EXCLUDE)
execute_process(
    COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${kda_adapter}/prepare_sources.py" "${kda_third_party}" "${kda_root}"
    RESULT_VARIABLE kda_prepare_status
)
if(NOT kda_prepare_status EQUAL 0)
    message(FATAL_ERROR "Preparing the pinned FLA sources failed.")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${kda_adapter}/prepare_sources.py" "${kda_adapter}/prepare_specializations.inc")

set(kda_components chunk_kda_fwd recurrent_kda chunk_kda_fwd_prepare chunk_kda_fwd_finalize chunk_fwd_h)
foreach(component IN LISTS kda_components)
    list(APPEND op_definitions "${kda_source}/${component}/op_host/${component}_def.cpp")
endforeach()
set(kda_tiling
    "${kda_source}/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.cpp"
    "${kda_source}/recurrent_kda/op_host/recurrent_kda_infershape.cpp"
    "${kda_source}/recurrent_kda/op_host/recurrent_kda_tiling.cpp"
    "${kda_source}/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_infershape.cpp"
    "${kda_source}/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp"
    "${kda_source}/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_infershape.cpp"
    "${kda_source}/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling.cpp"
    "${kda_source}/chunk_fwd_h/op_host/chunk_fwd_h_tiling.cpp"
)
set(kda_api
    "${kda_source}/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp"
    "${kda_source}/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd.cpp"
    "${kda_source}/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp"
    "${kda_source}/recurrent_kda/op_host/op_api/aclnn_recurrent_kda.cpp"
    "${kda_source}/recurrent_kda/op_host/op_api/recurrent_kda.cpp"
    "${kda_source}/chunk_kda_fwd_prepare/op_host/op_api/aclnn_chunk_kda_fwd_prepare.cpp"
    "${kda_source}/chunk_kda_fwd_prepare/op_host/op_api/chunk_kda_fwd_prepare.cpp"
    "${kda_source}/chunk_kda_fwd_finalize/op_host/op_api/aclnn_chunk_kda_fwd_finalize.cpp"
    "${kda_source}/chunk_kda_fwd_finalize/op_host/op_api/chunk_kda_fwd_finalize.cpp"
    "${kda_source}/chunk_fwd_h/op_host/op_api/aclnn_chunk_fwd_h.cpp"
    "${kda_source}/chunk_fwd_h/op_host/op_api/chunk_fwd_h.cpp"
)
