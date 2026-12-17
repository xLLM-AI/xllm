include(cc_library)

file(GLOB_RECURSE MLU_HEADER_FILES
  "${CMAKE_CURRENT_LIST_DIR}/*.h"
)

file(GLOB_RECURSE MLU_SOURCE_FILES
  "${CMAKE_CURRENT_LIST_DIR}/*.cpp"
)

set(MLU_KERNEL_DEPS
  torch
  :platform
  :triton_jit
  cnclep
  torch_mlu
  -Wl,--no-as-needed
  torch_mlu_ops
  ${MLU_CNRT_LIBRARY}
  -Wl,--as-needed
  # torch_mlu_ops uses Python symbols even in native executables.
  "-Wl,--push-state,--no-as-needed,$<TARGET_FILE:Python::Python>,--pop-state"
)

cc_library(
  NAME
    mlu_kernels
  HDRS
    ${MLU_HEADER_FILES}
  SRCS
    ${MLU_SOURCE_FILES}
  DEPS
    ${MLU_KERNEL_DEPS}
)
