// Preserve upstream arch35/A5 target.
#if defined(GDN_PREFILL_TARGET_A5) ||                  \
    (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#include "arch35/mega_gdn_decode.cpp"
#else
/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_gdn_decode_opt_kernel.h"

struct MegaGdnDecodeTilingData {
  int64_t batch_size;
  int64_t num_k_heads;
  int64_t num_v_heads;
  int64_t state_index_width;
};

extern "C" __global__ __aicore__ void xllm_kernel_mega_gdn_decode(
    GM_ADDR qkv,
    GM_ADDR z,
    GM_ADDR b,
    GM_ADDR a,
    GM_ADDR convWeight,
    GM_ADDR convState,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR ssmState,
    GM_ADDR readStateIndices,
    GM_ADDR writeStateIndices,
    GM_ADDR normWeight,
    GM_ADDR convOut,
    GM_ADDR convStateOut,
    GM_ADDR ssmStateOut,
    GM_ADDR out,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  KERNEL_TASK_TYPE(2001, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(2011, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(12001, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(12011, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(22001, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(22011, KERNEL_TYPE_MIX_AIV_1_0);
  if ASCEND_IS_AIC {
    return;
  }
  REGISTER_TILING_DEFAULT(MegaGdnDecodeTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaGdnDecodeTilingData, td, tiling);
  (void)workspace;

  const int32_t B = static_cast<int32_t>(td.batch_size);
  const int32_t NK = static_cast<int32_t>(td.num_k_heads);
  const int32_t NV = static_cast<int32_t>(td.num_v_heads);

  auto* pQkv = reinterpret_cast<__gm__ bfloat16_t*>(qkv);
  auto* pZ = reinterpret_cast<__gm__ bfloat16_t*>(z);
  auto* pB = reinterpret_cast<__gm__ bfloat16_t*>(b);
  auto* pA = reinterpret_cast<__gm__ bfloat16_t*>(a);
  auto* pCW = reinterpret_cast<__gm__ bfloat16_t*>(convWeight);
  auto* pCS = reinterpret_cast<__gm__ bfloat16_t*>(convState);
  auto* pAL = reinterpret_cast<__gm__ float*>(aLog);
  auto* pDT = reinterpret_cast<__gm__ float*>(dtBias);
  auto* pRI = reinterpret_cast<__gm__ int32_t*>(readStateIndices);
  auto* pWI = reinterpret_cast<__gm__ int32_t*>(writeStateIndices);
  auto* pNW = reinterpret_cast<__gm__ bfloat16_t*>(normWeight);
  auto* pCO = reinterpret_cast<__gm__ bfloat16_t*>(convOut);
  auto* pCSO = reinterpret_cast<__gm__ bfloat16_t*>(convStateOut);
  auto* pOut = reinterpret_cast<__gm__ bfloat16_t*>(out);

  // ---- FP32 ssm_state (keys 101..2011, unchanged) ----
  if (TILING_KEY_IS(101)) {
    mega_gdn_opt::RunUpfrontCoalescedV4<true, true>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(111)) {
    mega_gdn_opt::RunUpfrontCoalescedV4<false, true>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(104)) {
    mega_gdn_opt::RunUpfrontPureV6<true>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(114)) {
    mega_gdn_opt::RunUpfrontPureV6<false>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(102)) {
    mega_gdn_opt::RunUpfrontCoalescedV4<true, false>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(112)) {
    mega_gdn_opt::RunUpfrontCoalescedV4<false, false>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(103)) {
    mega_gdn_opt::RunMultiGrpStreamV4<true>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(113)) {
    mega_gdn_opt::RunMultiGrpStreamV4<false>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(2001)) {
    mega_gdn_opt::RunSplitIndices<true>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(2011)) {
    mega_gdn_opt::RunSplitIndices<false>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ float*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ float*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  }
  // ---- FP16 ssm_state (keys 10104..12011) ----
  else if (TILING_KEY_IS(10104)) {
    mega_gdn_opt::RunUpfrontPureLowPrec<true, half>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ half*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ half*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(10114)) {
    mega_gdn_opt::RunUpfrontPureLowPrec<false, half>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ half*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ half*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(10103)) {
    mega_gdn_opt::RunMultiGrpLowPrec<true, half>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ half*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ half*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(10113)) {
    mega_gdn_opt::RunMultiGrpLowPrec<false, half>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ half*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ half*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(12001)) {
    mega_gdn_opt::RunSplitIndicesLowPrec<true, half>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ half*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ half*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(12011)) {
    mega_gdn_opt::RunSplitIndicesLowPrec<false, half>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ half*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ half*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  }
  // ---- BF16 ssm_state (keys 20104..22011) ----
  else if (TILING_KEY_IS(20104)) {
    mega_gdn_opt::RunUpfrontPureLowPrec<true, bfloat16_t>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(20114)) {
    mega_gdn_opt::RunUpfrontPureLowPrec<false, bfloat16_t>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(20103)) {
    mega_gdn_opt::RunMultiGrpLowPrec<true, bfloat16_t>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(20113)) {
    mega_gdn_opt::RunMultiGrpLowPrec<false, bfloat16_t>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(22001)) {
    mega_gdn_opt::RunSplitIndicesLowPrec<true, bfloat16_t>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  } else if (TILING_KEY_IS(22011)) {
    mega_gdn_opt::RunSplitIndicesLowPrec<false, bfloat16_t>(
        pQkv,
        pZ,
        pB,
        pA,
        pCW,
        pCS,
        pAL,
        pDT,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmState),
        pRI,
        pWI,
        pNW,
        pCO,
        pCSO,
        reinterpret_cast<__gm__ bfloat16_t*>(ssmStateOut),
        pOut,
        B,
        NK,
        NV);
  }
}

#endif
