// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include "register/op_def_registry.h"

namespace ops {
class XllmKernelPpMatmulEinsum final : public OpDef {
 public:
  explicit XllmKernelPpMatmulEinsum(const char* name) : OpDef(name) {
    for (const auto* input : {"x", "weight"}) {
      Input(input)
          .ParamType(REQUIRED)
          .DataType({ge::DT_BF16})
          .Format({ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND})
          .IgnoreContiguous();
    }
    Output("output")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .IgnoreContiguous();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(false)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
        .ExtendCfgInfo("jitCompile.flag", "static_false")
        .ExtendCfgInfo("opFile.value", "xllm_kernel_pp_matmul_einsum");
    AICore().AddConfig("ascend910b", config);
    AICore().AddConfig("ascend910_93", config);
    AICore().AddConfig("ascend950", config);
  }
};

OP_ADD(XllmKernelPpMatmulEinsum);
}  // namespace ops
