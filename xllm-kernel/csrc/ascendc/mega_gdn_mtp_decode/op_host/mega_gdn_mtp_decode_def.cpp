/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include <vector>

#include "register/op_def_registry.h"

namespace ops {

class XllmKernelMegaGdnMtpDecode : public OpDef {
 public:
  explicit XllmKernelMegaGdnMtpDecode(const char* name) : OpDef(name) {
    const std::vector<ge::DataType> bf16Types = {
        ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
    const std::vector<ge::DataType> fp32Types = {
        ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    const std::vector<ge::DataType> int32Types = {
        ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
    const std::vector<ge::DataType> stateTypes = {
        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    const std::vector<ge::Format> ndFormats = {
        ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

    this->Input("qkv")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("z")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("b")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("a")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("convWeight")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("convState")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("aLog")
        .ParamType(REQUIRED)
        .DataType(fp32Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("dtBias")
        .ParamType(REQUIRED)
        .DataType(fp32Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("ssmState")
        .ParamType(REQUIRED)
        .DataType(stateTypes)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("readStateIndices")
        .ParamType(REQUIRED)
        .DataType(int32Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("writeStateIndices")
        .ParamType(REQUIRED)
        .DataType(int32Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("numAcceptedTokens")
        .ParamType(REQUIRED)
        .DataType(int32Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Input("normWeight")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Attr("flaSsmStateLayout").AttrType(OPTIONAL).Bool(true);

    this->Output("convOut")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Output("convStateOut")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Output("ssmStateOut")
        .ParamType(REQUIRED)
        .DataType(stateTypes)
        .FormatList(ndFormats)
        .AutoContiguous();
    this->Output("out")
        .ParamType(REQUIRED)
        .DataType(bf16Types)
        .FormatList(ndFormats)
        .AutoContiguous();

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(false)
        .DynamicRankSupportFlag(false)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(false)
        .ExtendCfgInfo("coreType.value", "AiCore");
    this->AICore().AddConfig("ascend910b", config);
    this->AICore().AddConfig("ascend910_93", config);
    this->AICore().AddConfig("ascend950", config);
  }
};

OP_ADD(XllmKernelMegaGdnMtpDecode);

}  // namespace ops
