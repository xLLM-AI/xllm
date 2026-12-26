include(cc_library)

if(USE_NPU)
  add_subdirectory("${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu"
                   "${CMAKE_BINARY_DIR}/xllm-kernel/npu")
endif()

if(USE_MLU)
  add_subdirectory(mlu)
endif()

if(USE_MUSA)
  add_subdirectory(musa)
elseif(USE_CUDA)
  add_subdirectory(cuda)
endif()

if(USE_ILU)
  add_subdirectory(ilu)
endif()

if(USE_DCU)
  add_subdirectory(dcu)
endif()

cc_library(
  NAME
    kernels
  HDRS
    param.h
    ops_api.h
    xllm_torch_ops.h
  SRCS
    ops_api.cpp
  COPTS
    ${_XLLM_MUSIFY_COPTS}
  DEPS
    torch
    $<$<BOOL:${USE_NPU}>:triton_adapter>
    $<$<BOOL:${USE_NPU}>:npu_kernels>
    $<$<BOOL:${USE_NPU}>:xllm_ops>
    $<$<BOOL:${USE_MLU}>:mlu_kernels>
    $<$<OR:$<BOOL:${USE_CUDA}>,$<BOOL:${USE_MUSA}>>:cuda_kernels>
    $<$<BOOL:${USE_ILU}>:ilu_kernels>
    $<$<BOOL:${USE_DCU}>:dcu_kernels>
)
