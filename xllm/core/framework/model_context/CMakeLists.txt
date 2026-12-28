include(cc_library)

cc_library(
  NAME
    model_context
  HDRS
    model_context.h
  SRCS
    model_context.cpp
  DEPS
    :cache_table_layout
    :config
    :platform
    :quantization
    torch
    $<$<BOOL:${USE_NPU}>:torch_npu>
)
