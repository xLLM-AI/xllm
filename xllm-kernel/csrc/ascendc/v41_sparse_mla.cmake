# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

set(smla "${CMAKE_CURRENT_SOURCE_DIR}/sparse_flash_mla")
set(smla_host "${smla}/op_host")
set(smla_metadata "${CMAKE_CURRENT_SOURCE_DIR}/sparse_flash_mla_metadata")
list(APPEND op_definitions "${smla_host}/sparse_flash_mla_def.cpp")
file(GLOB smla_checkers CONFIGURE_DEPENDS "${smla_host}/checkers/*.cpp")
list(APPEND sparse_attention_tiling
    "${smla_host}/sparse_flash_mla_infershape.cpp"
    "${smla_host}/sparse_flash_mla_tiling.cpp"
    ${smla_checkers}
    "${smla_metadata}/op_host/sparse_flash_mla_metadata_infershape.cpp"
)
set(smla_metadata_api
    "${smla_metadata}/op_host/op_api/aclnn_sparse_flash_mla_metadata.cpp"
    "${smla_metadata}/op_host/op_api/sparse_flash_mla_metadata.cpp"
)
set_property(SOURCE ${smla_metadata_api} APPEND PROPERTY
    COMPILE_DEFINITIONS OP_LOG_LIBOPAPI_ONLY)
set_property(SOURCE ${smla_metadata_api} APPEND PROPERTY
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}" "${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common")
set_property(SOURCE ${smla_checkers} "${smla_host}/sparse_flash_mla_tiling.cpp"
    "${smla_host}/sparse_flash_mla_infershape.cpp" APPEND PROPERTY
    INCLUDE_DIRECTORIES "${smla_host}" "${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common")
list(APPEND sparse_attention_api
    "${ASCEND_AUTOGEN_PATH}/aclnn_xllm_kernel_sparse_flash_mla.cpp"
    ${smla_metadata_api}
)
list(APPEND v41_metadata_graph_sources "${smla_metadata}/op_graph/sparse_flash_mla_metadata_proto.cpp")
list(APPEND v41_aicpu_components sparse_flash_mla_metadata)
list(APPEND v41_aicpu_headers
    "${smla}/op_kernel/sparse_flash_mla_kernel_metadata.h"
    "${smla}/op_kernel/arch35/common/smla_metadata_common.h"
)
macro(v41_sparse_mla_kernel)
    npu_op_kernel_sources(ascendc_kernels OP_TYPE XllmKernelSparseFlashMla
        KERNEL_DIR sparse_flash_mla/op_kernel KERNEL_FILE xllm_kernel_sparse_flash_mla.cpp)
    npu_op_kernel_options(ascendc_kernels XllmKernelSparseFlashMla
        OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations -Werror
        -mllvm -cce-vf-remove-membar=false -mllvm -cce-aicore-hoist-movemask=false)
endmacro()
install(FILES "${smla_metadata}/op_host/op_api/aclnn_sparse_flash_mla_metadata.h"
    DESTINATION "packages/vendors/${vendor}/op_api/include"
    RENAME aclnn_xllm_kernel_sparse_flash_mla_metadata.h)
