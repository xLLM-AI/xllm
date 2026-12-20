// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include "register/op_def_registry.h"

namespace ops {
class XllmKernelReshapePagedCache final : public OpDef {
 public:
  explicit XllmKernelReshapePagedCache(const char* name) : OpDef(name) {
    const std::initializer_list<ge::DataType> types = {ge::DT_FLOAT16,
                                                       ge::DT_BF16,
                                                       ge::DT_INT8,
                                                       ge::DT_FLOAT16,
                                                       ge::DT_BF16,
                                                       ge::DT_INT8};
    const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND,
                                                  ge::FORMAT_ND,
                                                  ge::FORMAT_ND,
                                                  ge::FORMAT_ND,
                                                  ge::FORMAT_ND,
                                                  ge::FORMAT_ND};
    const std::initializer_list<ge::Format> cache_formats = {
        ge::FORMAT_ND,
        ge::FORMAT_ND,
        ge::FORMAT_ND,
        ge::FORMAT_FRACTAL_NZ,
        ge::FORMAT_FRACTAL_NZ,
        ge::FORMAT_FRACTAL_NZ};

    for (const char* input : {"key", "value"}) {
      Input(input)
          .ParamType(REQUIRED)
          .DataType(types)
          .Format(nd)
          .UnknownShapeFormat(nd)
          .IgnoreContiguous();
    }
    Input("slot_mapping")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32,
                   ge::DT_INT32,
                   ge::DT_INT32,
                   ge::DT_INT32,
                   ge::DT_INT32,
                   ge::DT_INT32})
        .Format(nd)
        .UnknownShapeFormat(nd);
    for (const char* input : {"key_cache", "value_cache"}) {
      Input(input)
          .ParamType(REQUIRED)
          .DataType(types)
          .Format(cache_formats)
          .UnknownShapeFormat(cache_formats);
    }
    for (const char* output : {"key_cache_out", "value_cache_out"}) {
      Output(output)
          .ParamType(REQUIRED)
          .DataType(types)
          .Format(cache_formats)
          .UnknownShapeFormat(cache_formats);
    }
    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("opFile.value", "xllm_kernel_reshape_paged_cache");
    AICore().AddConfig("ascend910b", config);
    AICore().AddConfig("ascend910_93", config);
  }
};

OP_ADD(XllmKernelReshapePagedCache);
}  // namespace ops
