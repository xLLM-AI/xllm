add_subdirectory(weight)

include(cc_library)

cc_library(
  NAME
    model_loader
  HDRS
    hf_model_args.h
    hf_model_config.h
    hf_model_loader.h
    model_loader.h
  SRCS
    hf_model_args.cpp
    hf_model_config.cpp
    hf_model_loader.cpp
    model_loader.cpp
  DEPS
    :util
    :common
    :config
    :model
    :model_context
    :models
    :quantization
    :tokenizer
    torch
)
