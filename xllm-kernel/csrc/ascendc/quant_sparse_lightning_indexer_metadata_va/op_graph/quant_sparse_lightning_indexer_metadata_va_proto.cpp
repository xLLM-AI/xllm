// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

REG_OP(XllmKernelQuantSparseLightningIndexerMetadataVa)
    .OPTIONAL_INPUT(cu_seqlens_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(cu_seqlens_k, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seqused_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seqused_k, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(cmp_residual_k, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(candidate_block_length, TensorType({DT_INT32}))
    .OUTPUT(metadata, TensorType({DT_INT32}))
    .REQUIRED_ATTR(num_heads_q, Int)
    .REQUIRED_ATTR(num_heads_k, Int)
    .REQUIRED_ATTR(head_dim, Int)
    .REQUIRED_ATTR(topk, Int)
    .REQUIRED_ATTR(quant_mode, Int)
    .ATTR(batch_size, Int, 0)
    .ATTR(max_seqlen_q, Int, 0)
    .ATTR(max_seqlen_k, Int, 0)
    .ATTR(layout_q, String, "BSND")
    .ATTR(layout_k, String, "BSND")
    .ATTR(mask_mode, Int, 0)
    .ATTR(cmp_ratio, Int, 1)
    .REQUIRED_ATTR(aic_core_num, Int)
    .REQUIRED_ATTR(aiv_core_num, Int)
    .REQUIRED_ATTR(soc_version, String)
    .OP_END_FACTORY_REG(XllmKernelQuantSparseLightningIndexerMetadataVa)

}  // namespace ge
