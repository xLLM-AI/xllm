#ifndef MEGA_GDN_DECODE_OPT_KERNEL_H_
#define MEGA_GDN_DECODE_OPT_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"

namespace mega_gdn_opt {

constexpr int32_t kHeadDim = 128;
constexpr int32_t kSsmElems = 128 * 128;   // 16384 floats = 64 KB
constexpr int32_t kHalfElems = 64 * 128;   //  8192 floats = 32 KB
constexpr int32_t kMaxBatch = 32;
constexpr int32_t kDeferredCap = 16;

// Hardware FFTS cross-core sync for SplitIndices (KERNEL_TYPE_MIX_AIV_1_0, 0:1 AIV-only)
__aicore__ inline void SyncAllAiv(uint16_t flagId = 14) {
  pipe_barrier(PIPE_ALL);
  const uint16_t msg = static_cast<uint16_t>(0x1u + ((flagId & 0xfu) << 8));
  ffts_cross_core_sync(PIPE_MTE3, msg);
  wait_flag_dev(flagId);
}

// ============================================================================
// Davinci V220 (Ascend 910B / 910_93) Vector Primitives
// All assume set_mask_norm() + set_vector_mask(-1, -1) (64 FP32 lanes).
// ============================================================================

__aicore__ inline void Broadcast128(__ubuf__ float* dst, __ubuf__ float* src) {
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst),
        reinterpret_cast<__ubuf__ uint32_t*>(src),
        1, 8, 16);
}

__aicore__ inline void MatVec64FlaInit(__ubuf__ float* accPtr,
                                       __ubuf__ float* hHalfPtr,
                                       __ubuf__ float* brcVec64Ptr) {
  vmul(accPtr,      hHalfPtr,      brcVec64Ptr, 16, 1, 1, 0, 16, 16, 1);
  vmul(accPtr + 64, hHalfPtr + 64, brcVec64Ptr, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accPtr,      hHalfPtr + 2048,      brcVec64Ptr + 128, 16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 2048 + 64, brcVec64Ptr + 128, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accPtr,      hHalfPtr + 4096,      brcVec64Ptr + 256, 16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 4096 + 64, brcVec64Ptr + 256, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accPtr,      hHalfPtr + 6144,      brcVec64Ptr + 384, 16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 6144 + 64, brcVec64Ptr + 384, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
}

__aicore__ inline void MatVec64FlaAccum(__ubuf__ float* accPtr,
                                        __ubuf__ float* hHalfPtr,
                                        __ubuf__ float* brcVec64Ptr) {
  vmla(accPtr,      hHalfPtr,             brcVec64Ptr,       16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 64,        brcVec64Ptr,       16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accPtr,      hHalfPtr + 2048,      brcVec64Ptr + 128, 16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 2048 + 64, brcVec64Ptr + 128, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accPtr,      hHalfPtr + 4096,      brcVec64Ptr + 256, 16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 4096 + 64, brcVec64Ptr + 256, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  vmla(accPtr,      hHalfPtr + 6144,      brcVec64Ptr + 384, 16, 1, 1, 0, 16, 16, 1);
  vmla(accPtr + 64, hHalfPtr + 6144 + 64, brcVec64Ptr + 384, 16, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
}

__aicore__ inline void ReduceAcc16To1(__ubuf__ float* dst, __ubuf__ float* accPtr) {
  vadd(accPtr, accPtr, accPtr + 1024, 16, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(accPtr, accPtr, accPtr +  512,  8, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(accPtr, accPtr, accPtr +  256,  4, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(dst,    accPtr, accPtr +  128,  2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

__aicore__ inline void MatVec64NonFla(__ubuf__ float* dst64,
                                      __ubuf__ float* hHalfPtr,
                                      __ubuf__ float* vecPtr,
                                      __ubuf__ float* accPtr) {
  for (int32_t c = 0; c < 2; ++c) {
    __ubuf__ float* hChunk = hHalfPtr + c * 4096;
    vmul(accPtr,      hChunk,      vecPtr,      32, 1, 1, 1, 16, 16, 0);
    vmul(accPtr + 64, hChunk + 64, vecPtr + 64, 32, 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);
    vadd(accPtr, accPtr, accPtr + 64, 32, 1, 1, 1, 16, 16, 16);
    pipe_barrier(PIPE_V);
    vcadd(dst64 + c * 32, accPtr, 32, 1, 1, 16, 0);
    pipe_barrier(PIPE_V);
  }
}

__aicore__ inline void RankOneUpdate64Fla(__ubuf__ float* hHalfPtr,
                                          __ubuf__ float* deltaPtr,
                                          __ubuf__ float* brcK64Ptr) {
  vmla(hHalfPtr,      deltaPtr,      brcK64Ptr, 64, 1, 1, 0, 16, 0, 1);
  vmla(hHalfPtr + 64, deltaPtr + 64, brcK64Ptr, 64, 1, 1, 0, 16, 0, 1);
}

__aicore__ inline void RankOneUpdate64NonFla(__ubuf__ float* hHalfPtr,
                                             __ubuf__ float* kPtr,
                                             __ubuf__ float* delta64Ptr,
                                             __ubuf__ float* brcTmpPtr) {
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmpPtr),
        reinterpret_cast<__ubuf__ uint32_t*>(delta64Ptr),
        1, 8, 8);
  pipe_barrier(PIPE_V);
  vmla(hHalfPtr,      kPtr,      brcTmpPtr, 64, 1, 1, 0, 16, 0, 1);
  vmla(hHalfPtr + 64, kPtr + 64, brcTmpPtr, 64, 1, 1, 0, 16, 0, 1);
}

template <bool Fla>
__aicore__ inline void MatVec128(__ubuf__ float* dst,
                                 __ubuf__ float* hPtr,
                                 __ubuf__ float* vecPtr,
                                 __ubuf__ float* brcVecPtr,
                                 __ubuf__ float* accPtr) {
  if constexpr (Fla) {
    (void)vecPtr;
    vmul(accPtr,      hPtr,      brcVecPtr, 32, 1, 1, 0, 16, 16, 1);
    vmul(accPtr + 64, hPtr + 64, brcVecPtr, 32, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
    vmla(accPtr,      hPtr + 4096,      brcVecPtr + 256, 32, 1, 1, 0, 16, 16, 1);
    vmla(accPtr + 64, hPtr + 4096 + 64, brcVecPtr + 256, 32, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
    vmla(accPtr,      hPtr + 8192,      brcVecPtr + 512, 32, 1, 1, 0, 16, 16, 1);
    vmla(accPtr + 64, hPtr + 8192 + 64, brcVecPtr + 512, 32, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
    vmla(accPtr,      hPtr + 12288,      brcVecPtr + 768, 32, 1, 1, 0, 16, 16, 1);
    vmla(accPtr + 64, hPtr + 12288 + 64, brcVecPtr + 768, 32, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
    vadd(accPtr, accPtr, accPtr + 2048, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(accPtr, accPtr, accPtr + 1024, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(accPtr, accPtr, accPtr +  512,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(accPtr, accPtr, accPtr +  256,  4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst,    accPtr, accPtr +  128,  2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    (void)brcVecPtr;
    for (int32_t c = 0; c < 4; ++c) {
      __ubuf__ float* hChunk = hPtr + c * 4096;
      vmul(accPtr,      hChunk,      vecPtr,      32, 1, 1, 1, 16, 16, 0);
      vmul(accPtr + 64, hChunk + 64, vecPtr + 64, 32, 1, 1, 1, 16, 16, 0);
      pipe_barrier(PIPE_V);
      vadd(accPtr, accPtr, accPtr + 64, 32, 1, 1, 1, 16, 16, 16);
      pipe_barrier(PIPE_V);
      vcadd(dst + c * 32, accPtr, 32, 1, 1, 16, 0);
      pipe_barrier(PIPE_V);
    }
  }
}

template <bool Fla>
__aicore__ inline void RankOneUpdate128(__ubuf__ float* hPtr,
                                        __ubuf__ float* kPtr,
                                        __ubuf__ float* deltaPtr,
                                        __ubuf__ float* brcKPtr,
                                        __ubuf__ float* brcTmpPtr) {
  if constexpr (Fla) {
    (void)kPtr;
    (void)brcTmpPtr;
    vmla(hPtr,      deltaPtr,      brcKPtr, 128, 1, 1, 0, 16, 0, 1);
    vmla(hPtr + 64, deltaPtr + 64, brcKPtr, 128, 1, 1, 0, 16, 0, 1);
  } else {
    (void)brcKPtr;
    Broadcast128(brcTmpPtr, deltaPtr);
    pipe_barrier(PIPE_V);
    vmla(hPtr,      kPtr,      brcTmpPtr, 128, 1, 1, 0, 16, 0, 1);
    vmla(hPtr + 64, kPtr + 64, brcTmpPtr, 128, 1, 1, 0, 16, 0, 1);
  }
}

// Normalize contiguous [Q[0..G-1]; K[0..G-1]] (G <= 4, so 2*G <= 8 -> 1 vbrcb repeat!)
__aicore__ inline void NormalizeQkBatch(int32_t G,
                                        __ubuf__ float* qkBatchPtr,
                                        __ubuf__ float* tmpPtr,
                                        __ubuf__ float* sumPtr,
                                        __ubuf__ float* brcNormPtr) {
  const int32_t M = 2 * G;  // <= 8
  vmul(tmpPtr, qkBatchPtr, qkBatchPtr, 2 * M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(tmpPtr, tmpPtr, tmpPtr + 64, M, 1, 1, 1, 16, 16, 16);
  pipe_barrier(PIPE_V);
  vcadd(sumPtr, tmpPtr, M, 1, 1, 16, 0);
  pipe_barrier(PIPE_V);
  vadds(sumPtr, sumPtr, 1.0e-6f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsqrt(sumPtr, sumPtr, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcNormPtr),
        reinterpret_cast<__ubuf__ uint32_t*>(sumPtr),
        1, 8, 1);
  pipe_barrier(PIPE_V);
  vdiv(qkBatchPtr,      qkBatchPtr,      brcNormPtr, M, 1, 1, 0, 16, 16, 1);
  vdiv(qkBatchPtr + 64, qkBatchPtr + 64, brcNormPtr, M, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  // Scale ALL Q[0..G-1] by 1/sqrt(128) in ONE instruction!
  vmuls(qkBatchPtr, qkBatchPtr, 0.0883883461356163f, 2 * G, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

template <bool ComputeBrc>
__aicore__ inline void NormalizeQkPair(__ubuf__ float* qkPtr,
                                       __ubuf__ float* tmpPtr,
                                       __ubuf__ float* sumPtr,
                                       __ubuf__ float* brcNormPtr,
                                       __ubuf__ float* brcQPtr,
                                       __ubuf__ float* brcKPtr) {
  __ubuf__ float* qPtr = qkPtr;
  __ubuf__ float* kPtr = qkPtr + 128;
  vmul(tmpPtr, qkPtr, qkPtr, 4, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(tmpPtr, tmpPtr, tmpPtr + 64, 2, 1, 1, 1, 16, 16, 16);
  pipe_barrier(PIPE_V);
  vcadd(sumPtr, tmpPtr, 2, 1, 1, 16, 0);
  pipe_barrier(PIPE_V);
  vadds(sumPtr, sumPtr, 1.0e-6f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsqrt(sumPtr, sumPtr, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcNormPtr),
        reinterpret_cast<__ubuf__ uint32_t*>(sumPtr),
        1, 8, 1);
  pipe_barrier(PIPE_V);
  vdiv(qPtr, qPtr, brcNormPtr,     2, 1, 1, 0, 8, 8, 0);
  vdiv(kPtr, kPtr, brcNormPtr + 8, 2, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);
  vmuls(qPtr, qPtr, 0.0883883461356163f, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if constexpr (ComputeBrc) {
    Broadcast128(brcQPtr, qPtr);
    Broadcast128(brcKPtr, kPtr);
    pipe_barrier(PIPE_V);
  }
}

__aicore__ inline void ComputeGates64(__ubuf__ float* decayOut,
                                      __ubuf__ float* betaOut,
                                      __ubuf__ float* aFp32,
                                      __ubuf__ float* bFp32,
                                      __ubuf__ float* aLogFp32,
                                      __ubuf__ float* dtBiasFp32,
                                      __ubuf__ float* tmp0,
                                      __ubuf__ float* tmp1,
                                      __ubuf__ float* ones64,
                                      __ubuf__ float* twenty64) {
  vmuls(tmp0, bFp32, -1.0f, 1, 1, 1, 8, 8);
  vadd(tmp1, aFp32, dtBiasFp32, 1, 1, 1, 1, 8, 8, 8);
  vexp(decayOut, aLogFp32, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vexp(tmp0, tmp0, 1, 1, 1, 8, 8);
  vmin(betaOut, tmp1, twenty64, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vadds(tmp0, tmp0, 1.0f, 1, 1, 1, 8, 8);
  vexp(betaOut, betaOut, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vadds(betaOut, betaOut, 1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vln(betaOut, betaOut, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vmax(tmp1, tmp1, betaOut, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vdiv(betaOut, ones64, tmp0, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vmul(decayOut, decayOut, tmp1, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(decayOut, decayOut, -1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(decayOut, decayOut, 1, 1, 1, 8, 8);
}

__aicore__ inline void BatchedRmsNormSilu(int32_t M,
                                          __ubuf__ bfloat16_t* outBf16,
                                          __ubuf__ bfloat16_t* readoutBf16,
                                          __ubuf__ bfloat16_t* zBf16,
                                          __ubuf__ float* normWFp32,
                                          __ubuf__ float* workFp32,
                                          __ubuf__ float* rmsBuf,
                                          __ubuf__ float* brcRmsBuf) {
  const int32_t rep2M = 2 * M;
  __ubuf__ float* xFp32 = workFp32;
  __ubuf__ float* zFp32 = workFp32 + M * 128;
  __ubuf__ float* tmpFp32 = workFp32 + 2 * M * 128;

  pipe_barrier(PIPE_V);
  vconv_bf162f32(xFp32, readoutBf16, rep2M, 1, 1, 8, 4);
  vconv_bf162f32(zFp32, zBf16,       rep2M, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  vmul(tmpFp32, xFp32, xFp32, rep2M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(tmpFp32, tmpFp32, tmpFp32 + 64, M, 1, 1, 1, 16, 16, 16);
  pipe_barrier(PIPE_V);
  vcadd(rmsBuf, tmpFp32, M, 1, 1, 16, 0);
  pipe_barrier(PIPE_V);

  vmuls(rmsBuf, rmsBuf, 1.0f / 128.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(rmsBuf, rmsBuf, 1.0e-6f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsqrt(rmsBuf, rmsBuf, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  const uint8_t brcRep = static_cast<uint8_t>((M + 7) / 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcRmsBuf),
        reinterpret_cast<__ubuf__ uint32_t*>(rmsBuf),
        1, 8, brcRep);
  pipe_barrier(PIPE_V);

  vdiv(xFp32,      xFp32,      brcRmsBuf, M, 1, 1, 0, 16, 16, 1);
  vdiv(xFp32 + 64, xFp32 + 64, brcRmsBuf, M, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);

  vmul(xFp32,      xFp32,      normWFp32,      M, 1, 1, 1, 16, 16, 0);
  vmul(xFp32 + 64, xFp32 + 64, normWFp32 + 64, M, 1, 1, 1, 16, 16, 0);
  vmuls(tmpFp32, zFp32, -1.0f, rep2M, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(tmpFp32, tmpFp32, rep2M, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(tmpFp32, tmpFp32, 1.0f, rep2M, 1, 1, 8, 8);
  vmul(xFp32, xFp32, zFp32, rep2M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vdiv(xFp32, xFp32, tmpFp32, rep2M, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(outBf16, xFp32, rep2M, 1, 1, 4, 8);
}

__aicore__ inline void StoreCoalescedOut(
    __gm__ bfloat16_t* outGm,
    __ubuf__ bfloat16_t* defOutBf16,
    const int32_t* defOutB,
    const int32_t* defOutHv,
    int32_t defCount,
    int32_t vWidth) {
  int32_t i = 0;
  while (i < defCount) {
    const int32_t b0 = defOutB[i];
    const int32_t hv0 = defOutHv[i];
    int32_t run = 1;
    while (i + run < defCount && defOutB[i + run] == b0 && defOutHv[i + run] == hv0 + run) {
      ++run;
    }
    copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * vWidth +
                        static_cast<int64_t>(hv0) * kHeadDim,
                    defOutBf16 + i * kHeadDim,
                    0, 1, static_cast<uint16_t>(run * 8), 0, 0);
    i += run;
  }
}

__aicore__ inline void LoadCoalescedZ(
    __ubuf__ bfloat16_t* defZBf16,
    __gm__ bfloat16_t* zGm,
    const int32_t* headB,
    const int32_t* headHv,
    int32_t startIdx,
    int32_t count,
    int32_t vWidth) {
  int32_t i = 0;
  while (i < count) {
    const int32_t b0 = headB[startIdx + i];
    const int32_t hv0 = headHv[startIdx + i];
    int32_t run = 1;
    while (i + run < count && headB[startIdx + i + run] == b0 &&
           headHv[startIdx + i + run] == hv0 + run) {
      ++run;
    }
    copy_gm_to_ubuf(defZBf16 + i * kHeadDim,
                    zGm + static_cast<int64_t>(b0) * vWidth +
                        static_cast<int64_t>(hv0) * kHeadDim,
                    0, 1, static_cast<uint16_t>(run * 8), 0, 0);
    i += run;
  }
}

__aicore__ inline void IssueConvWeightLoad(
    __ubuf__ bfloat16_t* convWBf16,
    __gm__ bfloat16_t* convWGm,
    int32_t hk, int32_t NK, int32_t ratio, int32_t tilesPerGrp,
    int32_t convStrideBlk, int32_t convVStrideBlk) {
  const int32_t qOff = hk * kHeadDim;
  const int32_t kOff = (NK + hk) * kHeadDim;
  const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
  const uint16_t dstStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t dstStrideV = static_cast<uint16_t>(2 * 8);
  copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, static_cast<uint16_t>(convStrideBlk), dstStrideQ);
  copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, static_cast<uint16_t>(convStrideBlk), dstStrideQ);
  copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, static_cast<uint16_t>(8 * ratio), static_cast<uint16_t>(convVStrideBlk), dstStrideV);
}

__aicore__ inline void IssueConvInputLoad(
    __ubuf__ bfloat16_t* convInBf16,
    __gm__ bfloat16_t* convStateGm,
    __gm__ bfloat16_t* qkvGm,
    int32_t bIdx, int32_t rs, int32_t hk, int32_t NK, int32_t ratio,
    int32_t tilesPerGrp, int32_t rowElems, int32_t convDim,
    int32_t convStateStride, int32_t convStrideBlk, int32_t convVStrideBlk) {
  const int32_t qOff = hk * kHeadDim;
  const int32_t kOff = (NK + hk) * kHeadDim;
  const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
  const uint16_t dstStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t dstStrideV = static_cast<uint16_t>(2 * 8);
  __gm__ bfloat16_t* csBase = convStateGm + static_cast<int64_t>(rs) * convStateStride;
  copy_gm_to_ubuf(convInBf16 + 0,            csBase + qOff, 0, 3, 8, static_cast<uint16_t>(convStrideBlk), dstStrideQ);
  copy_gm_to_ubuf(convInBf16 + kHeadDim,     csBase + kOff, 0, 3, 8, static_cast<uint16_t>(convStrideBlk), dstStrideQ);
  copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), static_cast<uint16_t>(convVStrideBlk), dstStrideV);
  __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(bIdx) * convDim;
  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * rowElems;
  copy_gm_to_ubuf(row3 + 0,            qkvBase + qOff, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf(row3 + kHeadDim,     qkvBase + kOff, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf(row3 + 2 * kHeadDim, qkvBase + vOff, 0, 1, static_cast<uint16_t>(8 * ratio), 0, 0);
}

__aicore__ inline void IssueConvStores(
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __ubuf__ bfloat16_t* convOutBf16,
    __ubuf__ bfloat16_t* convInBf16,
    int32_t bIdx, int32_t ws, int32_t hk, int32_t NK, int32_t ratio,
    int32_t tilesPerGrp, int32_t rowElems, int32_t convDim,
    int32_t convStateStride, int32_t convStrideBlk, int32_t convVStrideBlk) {
  const int32_t qOff = hk * kHeadDim;
  const int32_t kOff = (NK + hk) * kHeadDim;
  const int32_t vOff = (2 * NK + hk * ratio) * kHeadDim;
  const uint16_t srcStrideQ = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t srcStrideV = static_cast<uint16_t>(2 * 8);
  __gm__ bfloat16_t* coBase = convOutGm + static_cast<int64_t>(bIdx) * convDim;
  copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,            0, 1, 8, 0, 0);
  copy_ubuf_to_gm(coBase + kOff, convOutBf16 + kHeadDim,     0, 1, 8, 0, 0);
  copy_ubuf_to_gm(coBase + vOff, convOutBf16 + 2 * kHeadDim, 0, 1, static_cast<uint16_t>(8 * ratio), 0, 0);
  __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws) * convStateStride;
  __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
  copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,            0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
  copy_ubuf_to_gm(csoBase + kOff, saveBase + kHeadDim,     0, 3, 8, srcStrideQ, static_cast<uint16_t>(convStrideBlk));
  copy_ubuf_to_gm(csoBase + vOff, saveBase + 2 * kHeadDim, 0, 3, static_cast<uint16_t>(8 * ratio), srcStrideV, static_cast<uint16_t>(convVStrideBlk));
  pipe_barrier(PIPE_MTE3);
}

template <bool Fla>
__aicore__ inline void ComputeConvAndNorm(
    __ubuf__ bfloat16_t* convWBf16,
    __ubuf__ bfloat16_t* convInBf16,
    __ubuf__ bfloat16_t* convOutBf16,
    __ubuf__ float* qkvFp32,
    __ubuf__ float* accBuf,
    __ubuf__ float* sumZeroBuf,
    __ubuf__ float* brcNormBuf,
    __ubuf__ float* brcQBuf,
    __ubuf__ float* brcKBuf,
    int32_t tilesPerGrp, int32_t rowElems) {
  const uint8_t rep = static_cast<uint8_t>(2 * tilesPerGrp);
  __ubuf__ float* convAcc = accBuf;
  __ubuf__ float* wTmp    = accBuf + 768;
  __ubuf__ float* inTmp   = accBuf + 1536;
  __ubuf__ float* siluTmp = accBuf + 2304;

  vconv_bf162f32(wTmp,  convWBf16,  rep, 1, 1, 8, 4);
  vconv_bf162f32(inTmp, convInBf16, rep, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  vmul(convAcc, wTmp, inTmp, rep, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  for (int32_t k = 1; k < 4; ++k) {
    vconv_bf162f32(wTmp,  convWBf16  + k * rowElems, rep, 1, 1, 8, 4);
    vconv_bf162f32(inTmp, convInBf16 + k * rowElems, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(convAcc, wTmp, inTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }

  vmuls(siluTmp, convAcc, -1.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(siluTmp, siluTmp, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(siluTmp, siluTmp, 1.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vdiv(convAcc, convAcc, siluTmp, rep, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vconv_f322bf16r(convOutBf16, convAcc, rep, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
  vconv_bf162f32(qkvFp32, convOutBf16, rep, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  NormalizeQkPair<Fla>(qkvFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
}

// ============================================================================
// TEMPLATE 1B (TILING_KEY 104/114): COMPILE-TIME EVENT_ID ZERO-BUBBLE B=16 ENGINE (v10)!
//   Guaranteed single-batch, G <= 3, totalTiles <= 12, totalHeads <= 8 (B=8,12,16 TP2/TP4/NV8/NonFla)
//   - Balanced Linear Bresenham ({4h,6h,6h} per physical triplet -> minimal cluster skew!)
//   - ALL set_flag/wait_flag use COMPILE-TIME LITERAL EVENT_ID0/1/2/6 -> ZERO event_t branch tables!
//   - h==0 (deferred Conv stores), BatchedRmsNormSilu(N-1), and H[last] (2x32KB drain split) ALL
//     hoisted outside the hot loop -> minimal scalar overhead & zero register spills!
//   - ZERO hBuf[1] touch by Conv1d -> H[0] + H[1] 128 KB pure burst at t=0.2us!
// ============================================================================
template <bool Fla, int32_t CurBuf, bool IsFirst>
__aicore__ inline void ProcessMidHeadV10(
    event_t curEv,
    event_t nextEv,
    int32_t h,
    int32_t curG,
    int32_t curR,
    int32_t totalHeads,
    __ubuf__ float* hBuf0,
    __ubuf__ float* hBuf1,
    __ubuf__ float* allQ,
    __ubuf__ float* allK,
    __ubuf__ float* allV,
    __ubuf__ float* brcQBuf,
    __ubuf__ float* brcKBuf,
    __ubuf__ float* brcDecayUb,
    __ubuf__ float* brcBetaUb,
    __ubuf__ float* accBuf,
    __ubuf__ float* predBuf,
    __ubuf__ float* deltaBuf,
    __ubuf__ bfloat16_t* defReadoutBf16,
    __gm__ float* ssmInBase,
    __gm__ float* ssmOutBase,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __ubuf__ bfloat16_t* convOutBf16,
    __ubuf__ bfloat16_t* convInBf16,
    int32_t b0,
    int32_t ws0,
    int32_t convDim,
    int32_t convStateStride,
    int32_t rowElems,
    int32_t qOff,
    int32_t kOff,
    int32_t vOff,
    int32_t ubKOff,
    int32_t ubVOff,
    uint16_t lenQ,
    uint16_t lenV,
    uint16_t gmStrQ,
    uint16_t gmStrV,
    uint16_t ubStrQ,
    uint16_t ubStrV) {
  __ubuf__ float* hPtr = (CurBuf == 0) ? hBuf0 : hBuf1;

  __ubuf__ float* qPtr = allQ + curG * kHeadDim;
  __ubuf__ float* kPtr = allK + curG * kHeadDim;
  __ubuf__ float* vPtr = allV + h * kHeadDim;
  if constexpr (Fla) {
    if (curR == 0) {
      Broadcast128(brcQBuf, qPtr);
      Broadcast128(brcKBuf, kPtr);
      pipe_barrier(PIPE_V);
    }
  }

  __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
  __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;
  __gm__ float* hOutDst = ssmOutBase + static_cast<int64_t>(h) * kSsmElems;

  wait_flag(PIPE_MTE2, PIPE_V, curEv);
  vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);

  MatVec128<Fla>(predBuf, hPtr, kPtr, brcKBuf, accBuf);

  vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);

  RankOneUpdate128<Fla>(hPtr, kPtr, deltaBuf, brcKBuf, brcQBuf);
  pipe_barrier(PIPE_V);

  set_flag(PIPE_V, PIPE_MTE3, curEv);
  wait_flag(PIPE_V, PIPE_MTE3, curEv);
  wait_flag(PIPE_MTE2, PIPE_MTE3, nextEv);
  copy_ubuf_to_gm(hOutDst, hPtr, 0, 1, 2048, 0, 0);
  if constexpr (IsFirst) {
    wait_flag(PIPE_V,    PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* coBase  = convOutGm + static_cast<int64_t>(b0) * convDim;
    __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
    __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
    copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,      0, 1, lenQ, 0, 0);
    copy_ubuf_to_gm(coBase + kOff, convOutBf16 + ubKOff, 0, 1, lenQ, 0, 0);
    copy_ubuf_to_gm(coBase + vOff, convOutBf16 + ubVOff, 0, 1, lenV, 0, 0);
    copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,      0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + kOff, saveBase + ubKOff, 0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + vOff, saveBase + ubVOff, 0, 3, lenV, ubStrV, gmStrV);
  }
  set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

  MatVec128<Fla>(predBuf, hPtr, qPtr, brcQBuf, accBuf);
  vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
  set_flag(PIPE_V, PIPE_MTE2, curEv);

  if (h + 2 < totalHeads) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, curEv);
    wait_flag(PIPE_V,    PIPE_MTE2, curEv);
    copy_gm_to_ubuf(hPtr, ssmInBase + static_cast<int64_t>(h + 2) * kSsmElems, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V,    curEv);
    set_flag(PIPE_MTE2, PIPE_MTE3, curEv);
  }
}

template <bool Fla>
__aicore__ inline void ProcessLastHeadSplitV10(
    event_t curEv,
    int32_t h,
    int32_t curG,
    int32_t curR,
    __ubuf__ float* hPtr,
    __ubuf__ float* allQ,
    __ubuf__ float* allK,
    __ubuf__ float* allV,
    __ubuf__ float* brcQBuf,
    __ubuf__ float* brcKBuf,
    __ubuf__ float* brcDecayUb,
    __ubuf__ float* brcBetaUb,
    __ubuf__ float* accBuf,
    __ubuf__ float* predBuf,
    __ubuf__ float* deltaBuf,
    __ubuf__ bfloat16_t* defReadoutBf16,
    __gm__ float* hOutDst) {
  __ubuf__ float* qPtr = allQ + curG * kHeadDim;
  __ubuf__ float* kPtr = allK + curG * kHeadDim;
  __ubuf__ float* vPtr = allV + h * kHeadDim;
  if constexpr (Fla) {
    if (curR == 0) {
      Broadcast128(brcQBuf, qPtr);
      Broadcast128(brcKBuf, kPtr);
      pipe_barrier(PIPE_V);
    }
  }

  __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
  __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;

  wait_flag(PIPE_MTE2, PIPE_V, curEv);
  vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);

  MatVec128<Fla>(predBuf, hPtr, kPtr, brcKBuf, accBuf);

  vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
  pipe_barrier(PIPE_V);

  __ubuf__ float* hTopPtr = hPtr;
  __ubuf__ float* hBotPtr = hPtr + kHalfElems;
  if constexpr (Fla) {
    RankOneUpdate64Fla(hTopPtr, deltaBuf, brcKBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, curEv);
    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    copy_ubuf_to_gm(hOutDst, hTopPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

    MatVec64FlaInit(accBuf, hTopPtr, brcQBuf);
    set_flag(PIPE_V, PIPE_MTE2, curEv);

    RankOneUpdate64Fla(hBotPtr, deltaBuf, brcKBuf + 512);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm(hOutDst + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);

    MatVec64FlaAccum(accBuf, hBotPtr, brcQBuf + 512);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    ReduceAcc16To1(predBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
  } else {
    RankOneUpdate64NonFla(hTopPtr, kPtr, deltaBuf, brcQBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, curEv);
    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    copy_ubuf_to_gm(hOutDst, hTopPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, curEv);
    MatVec64NonFla(predBuf, hTopPtr, qPtr, accBuf);
    set_flag(PIPE_V, PIPE_MTE2, curEv);

    RankOneUpdate64NonFla(hBotPtr, kPtr, deltaBuf + 64, brcQBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm(hOutDst + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    MatVec64NonFla(predBuf + 64, hBotPtr, qPtr, accBuf);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
  }
}

template <bool Fla>
__aicore__ inline void RunUpfrontPureV6(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ float* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ float* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t totalGroups = B * NK;
  const int32_t grpStart = (coreIdx * totalGroups) / coreNum;
  const int32_t G = ((coreIdx + 1) * totalGroups) / coreNum - grpStart;
  if (G <= 0) {
    return;
  }

  const int32_t b0  = grpStart / NK;
  const int32_t hk0 = grpStart % NK;
  const int32_t hv0 = hk0 * ratio;
  const int32_t totalHeads = G * ratio;       // <= 8 (at B=16 TP=2: 4 or 6)
  const int32_t totalTiles = G * tilesPerGrp; // <= 12 (at B=16 TP=2: 8 or 12)
  const int32_t convTilesTotal = 2 * NK + NV;
  const int32_t convDim = convTilesTotal * kHeadDim;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = totalTiles * kHeadDim;

  // ---------------- Static UB Map: 195,840 B < 196,608 B ----------------
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195840);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float* hBuf0          = reinterpret_cast<__ubuf__ float*>(ub + 0);
  __ubuf__ float* hBuf1          = reinterpret_cast<__ubuf__ float*>(ub + 65536);
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* brcDecayUb     = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* brcBetaUb      = reinterpret_cast<__ubuf__ float*>(ub + 156416);
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 156672);
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 157440);
  __ubuf__ float* allQkvFp32     = reinterpret_cast<__ubuf__ float*>(ub + 157952);
  __ubuf__ float* normWFp32      = reinterpret_cast<__ubuf__ float*>(ub + 164096);
  __ubuf__ bfloat16_t* normWBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164864);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 166912);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168960);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 171008);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 171072);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171136);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171200);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 171264);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 171520);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 171776);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 172032);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 172288);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 172544);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 172800);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 173056);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 173312);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 173568);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 173824);
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 174080);

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(accBuf);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 174336);
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 186624);
  __ubuf__ float* convAccFp32      = reinterpret_cast<__ubuf__ float*>(ub + 189696);
  __ubuf__ float* convWTmp         = reinterpret_cast<__ubuf__ float*>(ub + 192768);
  __ubuf__ float* convInTmp        = brcKBuf;
  __ubuf__ float* convSiluTmp      = brcQBuf;

  // ---------------- Step 0: Ultra-Fast Upfront Loads ----------------
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, 4, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, 4, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  const int32_t flatHead0 = b0 * NV + hv0;
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b16(aGrpBf16,    aGm + flatHead0, 0, 1, static_cast<uint32_t>(totalHeads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b16(bGrpBf16,    bGm + flatHead0, 0, 1, static_cast<uint32_t>(totalHeads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hv0,    0, 1, static_cast<uint32_t>(totalHeads * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hv0,  0, 1, static_cast<uint32_t>(totalHeads * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  copy_gm_to_ubuf(defZBf16,
                  zGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                  0, 1, static_cast<uint16_t>(totalHeads * 8), 0, 0);

  const int32_t qOff = hk0 * kHeadDim;
  const int32_t kOff = (NK + hk0) * kHeadDim;
  const int32_t vOff = (2 * NK + hv0) * kHeadDim;
  const uint16_t lenQ = static_cast<uint16_t>(G * 8);
  const uint16_t lenV = static_cast<uint16_t>(totalHeads * 8);
  const uint16_t gmStrQ = static_cast<uint16_t>((convTilesTotal - G) * 8);
  const uint16_t gmStrV = static_cast<uint16_t>((convTilesTotal - totalHeads) * 8);
  const uint16_t ubStrQ = static_cast<uint16_t>((totalTiles - G) * 8);
  const uint16_t ubStrV = static_cast<uint16_t>((2 * G) * 8);
  const int32_t ubKOff  = G * kHeadDim;
  const int32_t ubVOff  = 2 * G * kHeadDim;

  copy_gm_to_ubuf(convWBf16 + 0,      convWGm + qOff, 0, 4, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convWBf16 + ubKOff, convWGm + kOff, 0, 4, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convWBf16 + ubVOff, convWGm + vOff, 0, 4, lenV, gmStrV, ubStrV);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  const int32_t rs0 = readIdxUb[0];
  const int32_t ws0 = writeIdxUb[0];

  __gm__ bfloat16_t* csBase  = convStateGm + static_cast<int64_t>(rs0) * convStateStride;
  __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(b0) * convDim;
  copy_gm_to_ubuf(convInBf16 + 0,      csBase + qOff, 0, 3, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convInBf16 + ubKOff, csBase + kOff, 0, 3, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convInBf16 + ubVOff, csBase + vOff, 0, 3, lenV, gmStrV, ubStrV);
  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * rowElems;
  copy_gm_to_ubuf(row3 + 0,      qkvBase + qOff, 0, 1, lenQ, 0, 0);
  copy_gm_to_ubuf(row3 + ubKOff, qkvBase + kOff, 0, 1, lenQ, 0, 0);
  copy_gm_to_ubuf(row3 + ubVOff, qkvBase + vOff, 0, 1, lenV, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  __gm__ float* ssmInBase  = ssmStateGm    + static_cast<int64_t>(rs0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems;
  __gm__ float* ssmOutBase = ssmStateOutGm + static_cast<int64_t>(ws0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems;

  copy_gm_to_ubuf(hBuf0, ssmInBase, 0, 1, 2048, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  if (totalHeads >= 2) {
    copy_gm_to_ubuf(hBuf1, ssmInBase + kSsmElems, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
  }

  // ---------------- Step 1 (100% Hidden Behind H[0] + H[1] MTE2): Gates + Conv1d + NormQK ----------------
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  vconv_bf162f32(aGrpFp32,  aGrpBf16,  1, 1, 1, 8, 4);
  vconv_bf162f32(bGrpFp32,  bGrpBf16,  1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                 gateTmp0, gateTmp1, ones64, twenty64);
  pipe_barrier(PIPE_V);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
        reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
        reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  for (int32_t tOff = 0; tOff < totalTiles; tOff += 6) {
    const int32_t cnt = (totalTiles - tOff) < 6 ? (totalTiles - tOff) : 6;
    const uint8_t rep = static_cast<uint8_t>(2 * cnt);
    const int32_t eOff = tOff * kHeadDim;
    vconv_bf162f32(convWTmp,  convWBf16  + eOff, rep, 1, 1, 8, 4);
    vconv_bf162f32(convInTmp, convInBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(convAccFp32, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 4; ++k) {
      vconv_bf162f32(convWTmp,  convWBf16  + k * rowElems + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + k * rowElems + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(convAccFp32, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
    vmuls(convSiluTmp, convAccFp32, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(convSiluTmp, convSiluTmp, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(convSiluTmp, convSiluTmp, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(convAccFp32, convAccFp32, convSiluTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(convOutBf16 + eOff, convAccFp32, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(allQkvFp32 + eOff, convOutBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

  NormalizeQkBatch(G, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);

  __ubuf__ float* allQ = allQkvFp32;
  __ubuf__ float* allK = allQkvFp32 + G * kHeadDim;
  __ubuf__ float* allV = allQkvFp32 + 2 * G * kHeadDim;

  // ---------------- Step 2: COMPILE-TIME EVENT_ID UNROLLED LOOP + HOISTED EPILOGUE ----------------
  if (totalHeads == 1) {
    if constexpr (Fla) {
      Broadcast128(brcQBuf, allQ);
      Broadcast128(brcKBuf, allK);
      pipe_barrier(PIPE_V);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(hBuf0,        hBuf0,        brcDecayUb, 128, 1, 1, 0, 8, 8, 0);
    vmul(hBuf0 + 8192, hBuf0 + 8192, brcDecayUb, 128, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    MatVec128<Fla>(predBuf, hBuf0, allK, brcKBuf, accBuf);
    vsub(deltaBuf, allV, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaUb, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    RankOneUpdate128<Fla>(hBuf0, allK, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(ssmOutBase, hBuf0, 0, 1, 2048, 0, 0);
    wait_flag(PIPE_V,    PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* coBase  = convOutGm + static_cast<int64_t>(b0) * convDim;
    __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
    __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
    copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,      0, 1, lenQ, 0, 0);
    copy_ubuf_to_gm(coBase + kOff, convOutBf16 + ubKOff, 0, 1, lenQ, 0, 0);
    copy_ubuf_to_gm(coBase + vOff, convOutBf16 + ubVOff, 0, 1, lenV, 0, 0);
    copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,      0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + kOff, saveBase + ubKOff, 0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + vOff, saveBase + ubVOff, 0, 3, lenV, ubStrV, gmStrV);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

    MatVec128<Fla>(predBuf, hBuf0, allQ, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16, predBuf, 2, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    BatchedRmsNormSilu(1, defOutBf16, defReadoutBf16, defZBf16,
                       normWFp32, accBuf, sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                    defOutBf16, 0, 1, 8, 0, 0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_ALL);
    return;
  }

  // totalHeads >= 2:
  const int32_t lastMid = totalHeads - 1;
  int32_t h = 0;
  int32_t curG = 0;
  int32_t curR = 0;

  // Hoisted h == 0 (CurBuf=0, IsFirst=true -> deferred Conv MTE3 stores, ZERO if(h==0) in loop!)
  ProcessMidHeadV10<Fla, 0, true>(
      EVENT_ID0, EVENT_ID1, 0, 0, 0, totalHeads, hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
      brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
      ssmInBase, ssmOutBase, convOutGm, convStateOutGm, convOutBf16, convInBf16,
      b0, ws0, convDim, convStateStride, rowElems, qOff, kOff, vOff, ubKOff, ubVOff,
      lenQ, lenV, gmStrQ, gmStrV, ubStrQ, ubStrV);
  h = 1;
  if (++curR == ratio) { curR = 0; ++curG; }

  // Tight 2x-unrolled mid loop: ALL EVENT_ID0/1 are COMPILE-TIME LITERALS!
  while (h < lastMid) {
    // ODD head (CurBuf = 1)
    ProcessMidHeadV10<Fla, 1, false>(
        EVENT_ID1, EVENT_ID0, h, curG, curR, totalHeads, hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
        brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
        ssmInBase, ssmOutBase, convOutGm, convStateOutGm, convOutBf16, convInBf16,
        b0, ws0, convDim, convStateStride, rowElems, qOff, kOff, vOff, ubKOff, ubVOff,
        lenQ, lenV, gmStrQ, gmStrV, ubStrQ, ubStrV);
    ++h;
    if (++curR == ratio) { curR = 0; ++curG; }

    if (h < lastMid) {
      // EVEN head (CurBuf = 0)
      ProcessMidHeadV10<Fla, 0, false>(
          EVENT_ID0, EVENT_ID1, h, curG, curR, totalHeads, hBuf0, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
          brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16,
          ssmInBase, ssmOutBase, convOutGm, convStateOutGm, convOutBf16, convInBf16,
          b0, ws0, convDim, convStateStride, rowElems, qOff, kOff, vOff, ubKOff, ubVOff,
          lenQ, lenV, gmStrQ, gmStrV, ubStrQ, ubStrV);
      ++h;
      if (++curR == ratio) { curR = 0; ++curG; }
    }
  }

  // Hoisted HIDDEN RMSNORM(N-1) overlapped with H[N-2] 64 KB MTE3!
  BatchedRmsNormSilu(lastMid, defOutBf16, defReadoutBf16, defZBf16,
                     normWFp32, accBuf, sumZeroBuf, brcNormBuf);

  // Hoisted H[last] with compile-time EVENT_ID + 2x32 KB RankOneUpdate/MTE3 drain split!
  __gm__ float* hLastOutDst = ssmOutBase + static_cast<int64_t>(lastMid) * kSsmElems;
  if (lastMid & 1) {
    ProcessLastHeadSplitV10<Fla>(
        EVENT_ID1, lastMid, curG, curR, hBuf1, allQ, allK, allV, brcQBuf, brcKBuf,
        brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16, hLastOutDst);
  } else {
    ProcessLastHeadSplitV10<Fla>(
        EVENT_ID0, lastMid, curG, curR, hBuf0, allQ, allK, allV, brcQBuf, brcKBuf,
        brcDecayUb, brcBetaUb, accBuf, predBuf, deltaBuf, defReadoutBf16, hLastOutDst);
  }

  // ---- Step 3: Final 1-Row RmsNormSilu (0.12 us!) + 1 Coalesced outGm Store ----
  BatchedRmsNormSilu(1,
                     defOutBf16     + lastMid * kHeadDim,
                     defReadoutBf16 + lastMid * kHeadDim,
                     defZBf16       + lastMid * kHeadDim,
                     normWFp32, accBuf, sumZeroBuf, brcNormBuf);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                  defOutBf16, 0, 1, static_cast<uint16_t>(totalHeads * 8), 0, 0);

  // Compile-time constant drain of EVENT_ID0, EVENT_ID1, EVENT_ID6!
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID6);
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// TEMPLATE 1 & 2 (TILING_KEY 101/111 & 102/112):
//   UPFRONT COALESCED SINGLE-BATCH ZERO-SYNC ENGINE (PURE AIV_ONLY!)
//   Primary engine for B=1, 2, 3, 4, 6, 8, 12, 16, 24 (TP=2, TP=4, 27B, NV8, NV32, NonFla)!
//   - Bresenham batch-major: ZERO batch crossings, 100% single-batch contiguous slices!
//   - 1-SHOT UPFRONT COALESCED CONV1D + SILU + BATCHED NORM_QK inside hBuf[1] while H[0] loads:
//       * Cuts 45 tiny interleaved Conv DMAs -> 15 coalesced DMAs!
//       * ZERO Conv DMAs & ZERO Conv/Norm compute inside the 6-head SSM loop!
//   - ZERO PIPE_V -> PIPE_S STALL: decay & beta broadcast via vbrcb directly on PIPE_V!
//   - H[0] AND H[1] BOTH prefetched upfront before loop (ZERO MTE2 gap between H[0] and H[1]!)
//   - 2 x 32 KB split on H[0] (half startup) AND H[last] (half drain), full 64 KB on middle heads!
//   - UB bank de-conflicted (hBuf=B0, accBuf=B8, brcK/Q/Decay/Beta=B16, deltaBuf=B24)!
// ============================================================================
template <bool Fla, bool SingleGroupPerCore>
__aicore__ inline void RunUpfrontCoalescedV4(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ float* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ float* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t totalGroups = B * NK;

  int32_t grpStart = 0;
  int32_t G = 0;
  if constexpr (SingleGroupPerCore) {
    grpStart = coreIdx;
    G = (coreIdx < totalGroups) ? 1 : 0;
  } else {
    grpStart = (coreIdx * totalGroups) / coreNum;
    G = ((coreIdx + 1) * totalGroups) / coreNum - grpStart;
  }
  if (G <= 0) {
    return;
  }

  // Guaranteed single-batch by host tiling: b0 owns contiguous hk0 .. hk0 + G - 1!
  const int32_t b0  = grpStart / NK;
  const int32_t hk0 = grpStart % NK;
  const int32_t hv0 = hk0 * ratio;
  const int32_t totalHeads = G * ratio;          // <= 16 (at B=16 TP=2: 4 or 6)
  const int32_t totalTiles = G * tilesPerGrp;    // <= 16 (at B=16 TP=2: 8 or 12)
  const int32_t convTilesTotal = 2 * NK + NV;
  const int32_t convDim = convTilesTotal * kHeadDim;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = totalTiles * kHeadDim;

  // ---------------- Bank De-Conflicted Static UB Map (192,256 B < 196,608 B) ----------------
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 193024);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  // Bank 0 (%1024 == 0): 2 x 64 KB Ping-Pong State Buffers (hBuf[1] also holds upfront Conv workspace!)
  __ubuf__ float* hBuf[2] = {
      reinterpret_cast<__ubuf__ float*>(ub + 0),
      reinterpret_cast<__ubuf__ float*>(ub + 65536),
  };
  // Bank 8 (%1024 == 256): 16 KB MatVec 32x128 Accumulator (also wTmp+inTmp during upfront Conv!)
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  // Bank 16 (%1024 == 512): brcK (4KB), brcQ (4KB), brcDecay (512B for 16 heads), brcBeta (512B)
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* brcDecayUb     = reinterpret_cast<__ubuf__ float*>(ub + 156160);  // %1024 == 512! (512B = 16*8)
  __ubuf__ float* brcBetaUb      = reinterpret_cast<__ubuf__ float*>(ub + 157184);  // %1024 == 512! (512B = 16*8)
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 158208);  // 512B
  // Bank 24 (%1024 == 768): deltaBuf (159488 % 1024 == 768!)
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 159488);  // 512B

  // Upfront Conv normalized Q[0..G-1], K[0..G-1], V[0..G*ratio-1] (max 16*512B = 8 KB!)
  __ubuf__ float* allQkvFp32     = reinterpret_cast<__ubuf__ float*>(ub + 160000);  // 8192B (160000..168192)
  __ubuf__ float* normWFp32      = reinterpret_cast<__ubuf__ float*>(ub + 168192);  // 512B
  __ubuf__ bfloat16_t* normWBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168704); // 256B

  // Deferred RMSNorm+SiLU caches (up to 16 heads -> 1 single batch, zero mid-loop flush!)
  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168960); // 4 KB
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 173056); // 4 KB
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 177152); // 4 KB

  // Small startup metadata & gate scratch
  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 181248);    // 64B
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 181312);    // 64B
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 181376); // 128B
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 181504); // 128B
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 181632);      // 256B
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 181888);      // 256B
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 182144);      // 256B
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 182400);      // 256B
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 182656);      // 256B
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 182912);      // 256B
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 183168);      // 256B
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 183424);      // 256B
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 183680);      // 256B
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 183936);      // 256B
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 184192);      // 256B
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 184448);      // 512B

  // Temporary upfront Conv workspace inside hBuf[1] (65,536 B):
  //   convWBf16   : [4, totalTiles*128] BF16 <= 16 KB (0 .. 16384)
  //   convInBf16  : [4, totalTiles*128] BF16 <= 16 KB (16384 .. 32768)
  //   convOutBf16 : [   totalTiles*128] BF16 <=  4 KB (32768 .. 36864)
  //   convAccFp32 : [   totalTiles*128] FP32 <=  8 KB (36864 .. 45056)
  //   siluTmpFp32 : [   totalTiles*128] FP32 <=  8 KB (45056 .. 53248)
  //   (wTmp <= 8 KB and inTmp <= 8 KB live in accBuf[0..16384]!)
  __ubuf__ uint8_t* convWs       = ub + 65536;
  __ubuf__ bfloat16_t* convWBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(convWs + 0);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(convWs + 16384);
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(convWs + 32768);
  __ubuf__ float* convAccFp32    = reinterpret_cast<__ubuf__ float*>(convWs + 36864);
  __ubuf__ float* siluTmpFp32    = reinterpret_cast<__ubuf__ float*>(convWs + 45056);

  // ---------------- Step 0: Ultra-Fast Upfront Loads ----------------
  // 1. Load ONLY the single int32 readSlot & writeSlot for batch b0 FIRST!
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, 4, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, 4, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  // 2. Immediately (NO WAIT!) load normW, a/b/aLog/dtBias (1 contiguous DMA each!),
  //    ALL Z rows (1 SINGLE DMA!), AND ALL G groups' ConvW (3 COALESCED DMAs!)!
  const int32_t flatHead0 = b0 * NV + hv0;
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b16(aGrpBf16,    aGm + flatHead0, 0, 1, static_cast<uint32_t>(totalHeads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b16(bGrpBf16,    bGm + flatHead0, 0, 1, static_cast<uint32_t>(totalHeads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hv0,    0, 1, static_cast<uint32_t>(totalHeads * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hv0,  0, 1, static_cast<uint32_t>(totalHeads * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  // Load ALL Z[b0, hv0..hv0+totalHeads-1] in ONE single contiguous DMA!
  copy_gm_to_ubuf(defZBf16,
                  zGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                  0, 1, static_cast<uint16_t>(totalHeads * 8), 0, 0);

  // Load ALL G groups' ConvW in 3 coalesced DMAs into hBuf[1]!
  const int32_t qOff = hk0 * kHeadDim;
  const int32_t kOff = (NK + hk0) * kHeadDim;
  const int32_t vOff = (2 * NK + hv0) * kHeadDim;
  const uint16_t lenQ = static_cast<uint16_t>(G * 8);
  const uint16_t lenV = static_cast<uint16_t>(totalHeads * 8);
  const uint16_t gmStrQ = static_cast<uint16_t>((convTilesTotal - G) * 8);
  const uint16_t gmStrV = static_cast<uint16_t>((convTilesTotal - totalHeads) * 8);
  const uint16_t ubStrQ = static_cast<uint16_t>((totalTiles - G) * 8);
  const uint16_t ubStrV = static_cast<uint16_t>((2 * G) * 8);
  const int32_t ubKOff  = G * kHeadDim;
  const int32_t ubVOff  = 2 * G * kHeadDim;

  copy_gm_to_ubuf(convWBf16 + 0,      convWGm + qOff, 0, 4, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convWBf16 + ubKOff, convWGm + kOff, 0, 4, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convWBf16 + ubVOff, convWGm + vOff, 0, 4, lenV, gmStrV, ubStrV);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  // Wait ONLY for the tiny 4-byte readIdx/writeIdx load!
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  const int32_t rs0 = readIdxUb[0];
  const int32_t ws0 = writeIdxUb[0];

  // 3. Load ALL G groups' ConvIn (6 coalesced DMAs into hBuf[1]) + IMMEDIATELY prefetch H[0] (2x32KB into hBuf[0])!
  __gm__ bfloat16_t* csBase  = convStateGm + static_cast<int64_t>(rs0) * convStateStride;
  __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(b0) * convDim;
  copy_gm_to_ubuf(convInBf16 + 0,      csBase + qOff, 0, 3, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convInBf16 + ubKOff, csBase + kOff, 0, 3, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convInBf16 + ubVOff, csBase + vOff, 0, 3, lenV, gmStrV, ubStrV);
  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * rowElems;
  copy_gm_to_ubuf(row3 + 0,      qkvBase + qOff, 0, 1, lenQ, 0, 0);
  copy_gm_to_ubuf(row3 + ubKOff, qkvBase + kOff, 0, 1, lenQ, 0, 0);
  copy_gm_to_ubuf(row3 + ubVOff, qkvBase + vOff, 0, 1, lenV, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  __gm__ float* ssmInBase  = ssmStateGm    + static_cast<int64_t>(rs0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems;
  __gm__ float* ssmOutBase = ssmStateOutGm + static_cast<int64_t>(ws0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems;

  // Issue H[0] as ONE full 64 KB contiguous burst into hBuf[0] RIGHT NOW!
  copy_gm_to_ubuf(hBuf[0], ssmInBase, 0, 1, 2048, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  // ---------------- Step 1 (Overlapped with H[0] MTE2!): Gates + 1-Shot All-G Conv1d + NormQK ----------------
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  vconv_bf162f32(aGrpFp32,  aGrpBf16,  1, 1, 1, 8, 4);
  vconv_bf162f32(bGrpFp32,  bGrpBf16,  1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                 gateTmp0, gateTmp1, ones64, twenty64);
  pipe_barrier(PIPE_V);
  const uint8_t gateBrcRep = static_cast<uint8_t>((totalHeads + 7) / 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
        reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
        reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  const uint8_t repConv = static_cast<uint8_t>(2 * totalTiles);
  __ubuf__ float* wTmp  = accBuf;
  __ubuf__ float* inTmp = accBuf + 2048;

  vconv_bf162f32(wTmp,  convWBf16,  repConv, 1, 1, 8, 4);
  vconv_bf162f32(inTmp, convInBf16, repConv, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  vmul(convAccFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  for (int32_t k = 1; k < 4; ++k) {
    vconv_bf162f32(wTmp,  convWBf16  + k * rowElems, repConv, 1, 1, 8, 4);
    vconv_bf162f32(inTmp, convInBf16 + k * rowElems, repConv, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmla(convAccFp32, wTmp, inTmp, repConv, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  vmuls(siluTmpFp32, convAccFp32, -1.0f, repConv, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(siluTmpFp32, siluTmpFp32, repConv, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(siluTmpFp32, siluTmpFp32, 1.0f, repConv, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vdiv(convAccFp32, convAccFp32, siluTmpFp32, repConv, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(convOutBf16, convAccFp32, repConv, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
  vconv_bf162f32(allQkvFp32, convOutBf16, repConv, 1, 1, 8, 4);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
  {
    __gm__ bfloat16_t* coBase  = convOutGm + static_cast<int64_t>(b0) * convDim;
    __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
    __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
    copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,      0, 1, lenQ, 0, 0);
    copy_ubuf_to_gm(coBase + kOff, convOutBf16 + ubKOff, 0, 1, lenQ, 0, 0);
    copy_ubuf_to_gm(coBase + vOff, convOutBf16 + ubVOff, 0, 1, lenV, 0, 0);
    copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,      0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + kOff, saveBase + ubKOff, 0, 3, lenQ, ubStrQ, gmStrQ);
    copy_ubuf_to_gm(csoBase + vOff, saveBase + ubVOff, 0, 3, lenV, ubStrV, gmStrV);
  }
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
  // Queue H[1] (full 64 KB) immediately behind H[0]; tag MTE2->MTE3(1) so H[0] MTE3 waits for H[1] MTE2!
  if (totalHeads >= 2) {
    copy_gm_to_ubuf(hBuf[1], ssmInBase + kSsmElems, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
  }

  pipe_barrier(PIPE_V);
  NormalizeQkBatch(G, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);

  __ubuf__ float* allQ = allQkvFp32;
  __ubuf__ float* allK = allQkvFp32 + G * kHeadDim;
  __ubuf__ float* allV = allQkvFp32 + 2 * G * kHeadDim;

  // ---------------- Step 2: NON-COLLIDING HBM MTE2/MTE3 + 100% OVERLAPPED VEC ----------------
  // Every MTE2 is a pure 64 KB READ (zero concurrent MTE3!);
  // Every MTE3 is a pure 64 KB WRITE (zero concurrent MTE2!);
  // All 5 VEC steps (A..E) overlap completely with MTE2(h+1) and MTE3(h-1)!
  int32_t curG = 0;
  int32_t curR = 0;
  for (int32_t h = 0; h < totalHeads; ++h) {
    const int32_t curBuf  = h & 1;
    const int32_t nextBuf = 1 - curBuf;
    const event_t curEv   = static_cast<event_t>(curBuf);
    const event_t nextEv  = static_cast<event_t>(nextBuf);
    const bool hasNext    = (h + 1 < totalHeads);
    const bool hasNext2   = (h + 2 < totalHeads);

    __ubuf__ float* qPtr = allQ + curG * kHeadDim;
    __ubuf__ float* kPtr = allK + curG * kHeadDim;
    __ubuf__ float* vPtr = allV + h * kHeadDim;
    if constexpr (Fla) {
      if (curR == 0) {
        Broadcast128(brcQBuf, qPtr);
        Broadcast128(brcKBuf, kPtr);
        pipe_barrier(PIPE_V);
      }
    }

    __ubuf__ float* hPtr = hBuf[curBuf];
    __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;
    __gm__ float* hOutDst = ssmOutBase + static_cast<int64_t>(h) * kSsmElems;

    // Wait H[h] in hBuf[curBuf] and run ALL 5 VEC steps (overlapped with H[h+1] MTE2!)
    wait_flag(PIPE_MTE2, PIPE_V, curEv);
    vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
    vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    MatVec128<Fla>(predBuf, hPtr, kPtr, brcKBuf, accBuf);

    vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    RankOneUpdate128<Fla>(hPtr, kPtr, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);

    // Wait for H[h+1] MTE2 to complete BEFORE launching H[h] MTE3 -> ZERO HBM R/W collision!
    set_flag(PIPE_V, PIPE_MTE3, curEv);
    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    if (hasNext) {
      wait_flag(PIPE_MTE2, PIPE_MTE3, nextEv);
    }
    copy_ubuf_to_gm(hOutDst, hPtr, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

    // Step E runs on PIPE_V while H[h] MTE3 is running (or H[h+1] MTE2 is finishing)
    MatVec128<Fla>(predBuf, hPtr, qPtr, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE2, curEv);

    // Immediately queue H[h+2] MTE2 into hBuf[curBuf] -> hardware starts it the instant H[h] MTE3 ends!
    if (hasNext2) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, curEv);
      wait_flag(PIPE_V,    PIPE_MTE2, curEv);
      copy_gm_to_ubuf(hBuf[curBuf],
                      ssmInBase + static_cast<int64_t>(h + 2) * kSsmElems,
                      0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V,    curEv);
      set_flag(PIPE_MTE2, PIPE_MTE3, curEv);
    }

    ++curR;
    if (curR == ratio) {
      curR = 0;
      ++curG;
    }
  }

  // ---- Step 3: Final Batched RMSNorm+SiLU OVERLAPPED with last head's MTE3 + 1 SINGLE out DMA! ----
  const int32_t lastBuf = (totalHeads - 1) & 1;
  const int32_t freeBuf = 1 - lastBuf;
  const event_t lastEv  = static_cast<event_t>(lastBuf);
  const event_t freeEv  = static_cast<event_t>(freeBuf);

  if (totalHeads >= 2) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, freeEv);
    wait_flag(PIPE_V,    PIPE_MTE2, freeEv);
  }
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  BatchedRmsNormSilu(totalHeads, defOutBf16, defReadoutBf16, defZBf16,
                     normWFp32, hBuf[freeBuf], sumZeroBuf, brcNormBuf);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                  defOutBf16, 0, 1, static_cast<uint16_t>(totalHeads * 8), 0, 0);

  wait_flag(PIPE_MTE3, PIPE_MTE2, lastEv);
  wait_flag(PIPE_V,    PIPE_MTE2, lastEv);
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// TEMPLATE 3 (TILING_KEY 103/113): MULTI-GROUP STREAMING ZERO-SYNC ENGINE
//   Handles large high-batch shapes (B=32, TP1 B=16, etc.) in pure AIV_ONLY
//   with Bresenham batch-major + ZERO V->S gate stall + bank de-conflict!
// ============================================================================
template <bool Fla>
__aicore__ inline void RunMultiGrpStreamV4(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ float* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ float* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t totalGroups = B * NK;
  const int32_t grpStart = (coreIdx * totalGroups) / coreNum;
  const int32_t grpCount = ((coreIdx + 1) * totalGroups) / coreNum - grpStart;
  if (grpCount <= 0) return;
  const int32_t grpEnd = grpStart + grpCount;

  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStrideBlk = (convDim - kHeadDim) * 2 / 32;
  const int32_t convVStrideBlk = (convDim - ratio * kHeadDim) * 2 / 32;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = tilesPerGrp * kHeadDim;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195584);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float* hBuf[2] = {
      reinterpret_cast<__ubuf__ float*>(ub + 0),
      reinterpret_cast<__ubuf__ float*>(ub + 65536),
  };
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);  // Bank 8
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);  // Bank 16
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);  // Bank 16
  __ubuf__ float* brcDecayUb     = reinterpret_cast<__ubuf__ float*>(ub + 156160);  // Bank 16 (2 KB = 64*8)
  __ubuf__ float* brcBetaUb      = reinterpret_cast<__ubuf__ float*>(ub + 158208);  // Bank 16 (2 KB = 64*8)
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 160512);  // Bank 24 (512B)
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 161024);  // 512B
  __ubuf__ float* qkvFp32        = reinterpret_cast<__ubuf__ float*>(ub + 161536);  // 3 KB

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608); // 6 KB
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 170752); // 6 KB
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 176896); // 1.5 KB
  __ubuf__ float* normWFp32        = reinterpret_cast<__ubuf__ float*>(ub + 178432);      // 512B
  __ubuf__ bfloat16_t* normWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 178944); // 256B

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 179200); // 4 KB
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 183296); // 4 KB
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 187392); // 4 KB

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 191488);     // 128B
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 191616);     // 128B
  __ubuf__ float* aLogUb         = reinterpret_cast<__ubuf__ float*>(ub + 191744);       // 256B
  __ubuf__ float* dtBiasUb       = reinterpret_cast<__ubuf__ float*>(ub + 192000);       // 256B
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 192256);  // 128B
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 192384);  // 128B
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 192512);       // 256B
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 192768);       // 256B
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 193024);       // 256B
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 193280);       // 256B
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 193536);       // 256B
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 193792);       // 256B
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 194048);       // 256B
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 194304);       // 256B
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 194560);       // 256B
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 194816);       // 256B
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 195072);       // 256B
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 195072);       // shared? Wait: use 195072+256!
  // Wait: 195072 + 256 = 195328, + 512 = 195840! Let's check exact: reuse brcNormBuf at 194048 (gateTmp0, unused after startup!)
  brcNormBuf = gateTmp0;  // 512B (gateTmp0 + gateTmp1 = 512B, 100% free after ComputeGates64!)

  const int32_t maxGrpsPerChunk = 64 / ratio;
  for (int32_t chunkGrpStart = grpStart; chunkGrpStart < grpEnd; chunkGrpStart += maxGrpsPerChunk) {
    const int32_t chunkGrpEnd =
        (chunkGrpStart + maxGrpsPerChunk < grpEnd) ? (chunkGrpStart + maxGrpsPerChunk) : grpEnd;
    const int32_t chunkGrpCount = chunkGrpEnd - chunkGrpStart;
    const int32_t totalOwnedHeads = chunkGrpCount * ratio;
    int32_t hBi[64], hHk[64], hHv[64], hR[64];
    {
      int32_t curBi = chunkGrpStart / NK;
      int32_t curHk = chunkGrpStart % NK;
      int32_t idx = 0;
      for (int32_t g = 0; g < chunkGrpCount; ++g) {
        const int32_t hvBase = curHk * ratio;
        for (int32_t r = 0; r < ratio; ++r) {
          hBi[idx] = curBi;
          hHk[idx] = curHk;
          hHv[idx] = hvBase + r;
          hR[idx]  = r;
          ++idx;
        }
        ++curHk;
        if (curHk == NK) {
          curHk = 0;
          ++curBi;
        }
      }
    }

    const int32_t b0 = hBi[0];
    const int32_t bLast = hBi[totalOwnedHeads - 1];
    const bool singleBatch = (b0 == bLast);
    const int32_t hk0 = hHk[0];
    const int32_t hv0 = hHv[0];
    const int32_t gateCount = totalOwnedHeads;
    const int32_t bSpan = bLast - b0 + 1;

  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  const int32_t flatHead0 = b0 * NV + hv0;
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b16(aGrpBf16, aGm + flatHead0, 0, 1, static_cast<uint32_t>(gateCount * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b16(bGrpBf16, bGm + flatHead0, 0, 1, static_cast<uint32_t>(gateCount * 2), 0, 0, 0, 0);
  if (singleBatch) {
    copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hv0,   0, 1, static_cast<uint32_t>(gateCount * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hv0, 0, 1, static_cast<uint32_t>(gateCount * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  } else {
    copy_gm_to_ubuf_align_b32(aLogUb,   aLogGm,   0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtBiasUb, dtBiasGm, 0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  }
  IssueConvWeightLoad(convWBf16, convWGm, hk0, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  int32_t rSlotLocal[kMaxBatch];
  int32_t wSlotLocal[kMaxBatch];
  for (int32_t j = 0; j < bSpan; ++j) {
    rSlotLocal[j] = readIdxUb[j];
    wSlotLocal[j] = writeIdxUb[j];
  }
  const int32_t rs0 = rSlotLocal[0];

  IssueConvInputLoad(convInBf16, convStateGm, qkvGm, b0, rs0, hk0, NK, ratio, tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  const int32_t firstZCnt = totalOwnedHeads < kDeferredCap ? totalOwnedHeads : kDeferredCap;
  LoadCoalescedZ(defZBf16, zGm, hBi, hHv, 0, firstZCnt, vWidth);

  __gm__ float* h0Src = ssmStateGm + static_cast<int64_t>(rs0) * ssmStateStride +
                        static_cast<int64_t>(hv0) * kSsmElems;
  copy_gm_to_ubuf(hBuf[0],              h0Src,              0, 1, 1024, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  copy_gm_to_ubuf(hBuf[0] + kHalfElems, h0Src + kHalfElems, 0, 1, 1024, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

  if (!singleBatch) {
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    for (int32_t i = 0; i < gateCount; ++i) {
      const int32_t hv = hHv[i];
      aLogGrpFp32[i] = aLogUb[hv];
      dtGrpFp32[i]   = dtBiasUb[hv];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
  }
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  vconv_bf162f32(aGrpFp32,  aGrpBf16,  1, 1, 1, 8, 4);
  vconv_bf162f32(bGrpFp32,  bGrpBf16,  1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                 gateTmp0, gateTmp1, ones64, twenty64);
  pipe_barrier(PIPE_V);
  const uint8_t gateBrcRep = static_cast<uint8_t>((gateCount + 7) / 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
        reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
        reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  ComputeConvAndNorm<Fla>(convWBf16, convInBf16, convOutBf16, qkvFp32, accBuf,
                          sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf, tilesPerGrp, rowElems);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
  IssueConvStores(convOutGm, convStateOutGm, convOutBf16, convInBf16,
                  b0, wSlotLocal[0], hk0, NK, ratio, tilesPerGrp, rowElems,
                  convDim, convStateStride, convStrideBlk, convVStrideBlk);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

  int32_t defCount = 0;
  int32_t defOutB[kDeferredCap];
  int32_t defOutHv[kDeferredCap];

  for (int32_t h = 0; h < totalOwnedHeads; ++h) {
    const int32_t bi = hBi[h];
    const int32_t hv = hHv[h];
    const int32_t r  = hR[h];
    const int32_t curBuf  = h & 1;
    const int32_t nextBuf = 1 - curBuf;
    const event_t curEv   = static_cast<event_t>(curBuf);
    const event_t nextEv  = static_cast<event_t>(nextBuf);
    const bool hasNext = (h + 1 < totalOwnedHeads);
    const bool nextStartsNewGrp = hasNext && (r == ratio - 1);

    if (hasNext) {
      if (h >= 1) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, nextEv);
        wait_flag(PIPE_V,    PIPE_MTE2, nextEv);
        if (h == 1) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
          wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID5);
        }
      }
      const int32_t nhk = hHk[h + 1];
      const int32_t nbi = hBi[h + 1];
      const int32_t nhv = hHv[h + 1];
      const int32_t nrs = rSlotLocal[nbi - b0];

      if (nextStartsNewGrp) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
        if (NK > 1) {
          IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        }
        IssueConvInputLoad(convInBf16, convStateGm, qkvGm, nbi, nrs, nhk, NK, ratio, tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      }

      __gm__ float* hNextSrc = ssmStateGm + static_cast<int64_t>(nrs) * ssmStateStride +
                               static_cast<int64_t>(nhv) * kSsmElems;
      if (h + 1 == totalOwnedHeads - 1) {
        copy_gm_to_ubuf(hBuf[nextBuf],              hNextSrc,              0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, nextEv);
        copy_gm_to_ubuf(hBuf[nextBuf] + kHalfElems, hNextSrc + kHalfElems, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
      } else {
        copy_gm_to_ubuf(hBuf[nextBuf], hNextSrc, 0, 1, 2048, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, nextEv);
      }
    }

    __ubuf__ float* hPtr = hBuf[curBuf];
    __ubuf__ float* qPtr = qkvFp32;
    __ubuf__ float* kPtr = qkvFp32 + kHeadDim;
    __ubuf__ float* vPtr = qkvFp32 + (2 + r) * kHeadDim;
    __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;
    __gm__ float* ssmOutBase = ssmStateOutGm +
        static_cast<int64_t>(wSlotLocal[bi - b0]) * ssmStateStride +
        static_cast<int64_t>(hv) * kSsmElems;

    const bool isSplitHead = (h == 0) || (h == totalOwnedHeads - 1);
    if (isSplitHead) {
      const event_t botEv = (h == 0) ? EVENT_ID5 : EVENT_ID6;
      __ubuf__ float* hTopPtr = hPtr;
      __ubuf__ float* hBotPtr = hPtr + kHalfElems;
      if constexpr (Fla) {
        wait_flag(PIPE_MTE2, PIPE_V, curEv);
        vmul(hTopPtr, hTopPtr, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec64FlaInit(accBuf, hTopPtr, brcKBuf);

        wait_flag(PIPE_MTE2, PIPE_V, botEv);
        vmul(hBotPtr, hBotPtr, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec64FlaAccum(accBuf, hBotPtr, brcKBuf + 512);
        ReduceAcc16To1(predBuf, accBuf);

        vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);

        RankOneUpdate64Fla(hTopPtr, deltaBuf, brcKBuf);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        copy_ubuf_to_gm(ssmOutBase, hTopPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

        MatVec64FlaInit(accBuf, hTopPtr, brcQBuf);
        set_flag(PIPE_V, PIPE_MTE2, curEv);

        RankOneUpdate64Fla(hBotPtr, deltaBuf, brcKBuf + 512);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, botEv);
        wait_flag(PIPE_V, PIPE_MTE3, botEv);
        copy_ubuf_to_gm(ssmOutBase + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, botEv);

        MatVec64FlaAccum(accBuf, hBotPtr, brcQBuf + 512);
        set_flag(PIPE_V, PIPE_MTE2, botEv);
        ReduceAcc16To1(predBuf, accBuf);
        vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      } else {
        wait_flag(PIPE_MTE2, PIPE_V, curEv);
        vmul(hTopPtr, hTopPtr, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec64NonFla(predBuf, hTopPtr, kPtr, accBuf);
        vsub(deltaBuf, vPtr, predBuf, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(deltaBuf, deltaBuf, brcBetaH, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        RankOneUpdate64NonFla(hTopPtr, kPtr, deltaBuf, brcQBuf);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        copy_ubuf_to_gm(ssmOutBase, hTopPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, curEv);
        MatVec64NonFla(predBuf, hTopPtr, qPtr, accBuf);
        set_flag(PIPE_V, PIPE_MTE2, curEv);

        wait_flag(PIPE_MTE2, PIPE_V, botEv);
        vmul(hBotPtr, hBotPtr, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MatVec64NonFla(predBuf + 64, hBotPtr, kPtr, accBuf);
        vsub(deltaBuf + 64, vPtr + 64, predBuf + 64, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(deltaBuf + 64, deltaBuf + 64, brcBetaH, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        RankOneUpdate64NonFla(hBotPtr, kPtr, deltaBuf + 64, brcQBuf);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, botEv);
        wait_flag(PIPE_V, PIPE_MTE3, botEv);
        copy_ubuf_to_gm(ssmOutBase + kHalfElems, hBotPtr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, botEv);
        MatVec64NonFla(predBuf + 64, hBotPtr, qPtr, accBuf);
        set_flag(PIPE_V, PIPE_MTE2, botEv);
        vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      }
    } else {
      wait_flag(PIPE_MTE2, PIPE_V, curEv);
      vmul(hPtr,        hPtr,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      vmul(hPtr + 8192, hPtr + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);

      MatVec128<Fla>(predBuf, hPtr, kPtr, brcKBuf, accBuf);

      vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
      pipe_barrier(PIPE_V);

      RankOneUpdate128<Fla>(hPtr, kPtr, deltaBuf, brcKBuf, brcQBuf);
      pipe_barrier(PIPE_V);

      set_flag(PIPE_V, PIPE_MTE3, curEv);
      wait_flag(PIPE_V, PIPE_MTE3, curEv);
      copy_ubuf_to_gm(ssmOutBase, hPtr, 0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

      MatVec128<Fla>(predBuf, hPtr, qPtr, brcQBuf, accBuf);
      vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
      set_flag(PIPE_V, PIPE_MTE2, curEv);
    }

    defOutB[defCount]  = bi;
    defOutHv[defCount] = hv;
    defCount += 1;

    if (nextStartsNewGrp) {
      const int32_t nhk = hHk[h + 1];
      const int32_t nbi = hBi[h + 1];
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      ComputeConvAndNorm<Fla>(convWBf16, convInBf16, convOutBf16, qkvFp32, accBuf,
                              sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf, tilesPerGrp, rowElems);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      IssueConvStores(convOutGm, convStateOutGm, convOutBf16, convInBf16,
                      nbi, wSlotLocal[nbi - b0], nhk, NK, ratio, tilesPerGrp, rowElems,
                      convDim, convStateStride, convStrideBlk, convVStrideBlk);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }

    if (defCount == kDeferredCap && hasNext) {
      pipe_barrier(PIPE_ALL);
      BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16,
                         normWFp32, hBuf[curBuf], sumZeroBuf, brcNormBuf);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
      pipe_barrier(PIPE_ALL);
      defCount = 0;
      const int32_t rem = totalOwnedHeads - (h + 1);
      const int32_t zCnt = rem < kDeferredCap ? rem : kDeferredCap;
      LoadCoalescedZ(defZBf16, zGm, hBi, hHv, h + 1, zCnt, vWidth);
    }
  }

  const int32_t lastBuf = (totalOwnedHeads - 1) & 1;
  const int32_t freeBuf = 1 - lastBuf;
  const event_t lastEv  = static_cast<event_t>(lastBuf);
  const event_t freeEv  = static_cast<event_t>(freeBuf);

  if (totalOwnedHeads >= 2) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, freeEv);
    wait_flag(PIPE_V,    PIPE_MTE2, freeEv);
    if (totalOwnedHeads == 2) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
      wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID5);
    }
  }
  if (defCount > 0) {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16,
                       normWFp32, hBuf[freeBuf], sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, lastEv);
  wait_flag(PIPE_V,    PIPE_MTE2, lastEv);
  if (totalOwnedHeads == 1) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID5);
  } else {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID6);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
  pipe_barrier(PIPE_ALL);
  }  // end chunkGrpStart loop
}

// ============================================================================
// TEMPLATE 4 (TILING_KEY 2001/2011): SPLIT_INDICES (2D [B, 2] with -1 padding)
// ============================================================================
template <bool Fla>
__aicore__ inline void RunSplitIndices(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ float* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ float* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convTiles = convDim / kHeadDim;
  const int32_t convStrideBlk = (convDim - kHeadDim) * 2 / 32;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195584);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float* hBuf[2] = {
      reinterpret_cast<__ubuf__ float*>(ub + 0),
      reinterpret_cast<__ubuf__ float*>(ub + 65536),
  };
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* qkFp32         = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* vFp32          = reinterpret_cast<__ubuf__ float*>(ub + 157184);
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 157696);
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 158464);
  __ubuf__ bfloat16_t* qkBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 158976);
  __ubuf__ bfloat16_t* vBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 159488);
  __ubuf__ float* normWFp32      = reinterpret_cast<__ubuf__ float*>(ub + 159744);
  __ubuf__ bfloat16_t* normWBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 160256);
  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 160512);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168704);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 172800);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 173056);
  __ubuf__ float* aLogUb         = reinterpret_cast<__ubuf__ float*>(ub + 173312);
  __ubuf__ float* dtBiasUb       = reinterpret_cast<__ubuf__ float*>(ub + 173568);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 173824);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 173952);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 174080);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 174336);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 174592);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 174848);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 175104);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 175360);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 175616);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 175872);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 176128);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 176384);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 176640);
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 176896);

  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm,  0, 1, static_cast<uint32_t>(B * 8),  0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm, 0, 1, static_cast<uint32_t>(B * 8),  0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogUb,     aLogGm,     0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtBiasUb,   dtBiasGm,   0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

  int32_t rConvSlot[kMaxBatch], wConvSlot[kMaxBatch];
  int32_t rSsmSlot[kMaxBatch],  wSsmSlot[kMaxBatch];
  for (int32_t bi = 0; bi < B; ++bi) {
    rConvSlot[bi] = readIdxUb[bi * 2];
    wConvSlot[bi] = writeIdxUb[bi * 2];
    rSsmSlot[bi]  = readIdxUb[bi * 2 + 1];
    wSsmSlot[bi]  = writeIdxUb[bi * 2 + 1];
  }

  int32_t batchSplits = 1;
  if (B > 1 && convTiles < coreNum) {
    batchSplits = (coreNum + convTiles - 1) / convTiles;
    if (batchSplits > B) batchSplits = B;
    if (convTiles == 32 && coreNum == 48 && B >= 3) batchSplits = 3;
    else if (convTiles == 16 && coreNum == 48 && B >= 3) batchSplits = 3;
  }
  const int32_t totalConvTasks = convTiles * batchSplits;

  __ubuf__ bfloat16_t* cWBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 0);
  __ubuf__ float*      cWFp32    = reinterpret_cast<__ubuf__ float*>(ub + 1024);
  __ubuf__ bfloat16_t* cHist     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4096);
  __ubuf__ bfloat16_t* cOutBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 36864);
  __ubuf__ float*      cAccFp32  = reinterpret_cast<__ubuf__ float*>(ub + 65536);
  __ubuf__ float*      cInFp32   = reinterpret_cast<__ubuf__ float*>(ub + 81920);
  __ubuf__ float*      cSiluFp32 = reinterpret_cast<__ubuf__ float*>(ub + 98304);

  int32_t lastConvTile = -1;
  for (int32_t task = coreIdx; task < totalConvTasks; task += coreNum) {
    const int32_t cTile = task / batchSplits;
    const int32_t sIdx  = task % batchSplits;
    const int32_t bPerS = B / batchSplits;
    const int32_t bRem  = B % batchSplits;
    const int32_t bStart = sIdx * bPerS + (sIdx < bRem ? sIdx : bRem);
    const int32_t bEnd   = bStart + bPerS + (sIdx < bRem ? 1 : 0);
    const int32_t chOff  = cTile * kHeadDim;

    int32_t validB[kMaxBatch];
    int32_t M = 0;
    for (int32_t bi = bStart; bi < bEnd; ++bi) {
      if (rConvSlot[bi] < 0 || wConvSlot[bi] < 0) continue;
      validB[M++] = bi;
    }
    if (M == 0) continue;

    const int32_t mElems = M * kHeadDim;
    const uint16_t ubStride = static_cast<uint16_t>((M - 1) * 8);
    if (cTile != lastConvTile) {
      copy_gm_to_ubuf(cWBf16, convWGm + chOff, 0, 4, 8, static_cast<uint16_t>(convStrideBlk), 0);
    }
    for (int32_t m = 0; m < M; ++m) {
      const int32_t bi = validB[m];
      __gm__ bfloat16_t* csPtr = convStateGm + static_cast<int64_t>(rConvSlot[bi]) * convStateStride + chOff;
      copy_gm_to_ubuf(cHist + m * kHeadDim, csPtr, 0, 3, 8, static_cast<uint16_t>(convStrideBlk), ubStride);
      copy_gm_to_ubuf(cHist + 3 * mElems + m * kHeadDim, qkvGm + static_cast<int64_t>(bi) * convDim + chOff, 0, 1, 8, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (cTile != lastConvTile) {
      vconv_bf162f32(cWFp32, cWBf16, 8, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      lastConvTile = cTile;
    }
    const uint8_t rep = static_cast<uint8_t>(2 * M);
    vconv_bf162f32(cInFp32, cHist, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(cAccFp32,      cInFp32,      cWFp32,      M, 1, 1, 1, 16, 16, 0);
    vmul(cAccFp32 + 64, cInFp32 + 64, cWFp32 + 64, M, 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 4; ++k) {
      vconv_bf162f32(cInFp32, cHist + k * mElems, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(cAccFp32,      cInFp32,      cWFp32 + k * 128,      M, 1, 1, 1, 16, 16, 0);
      vmla(cAccFp32 + 64, cInFp32 + 64, cWFp32 + k * 128 + 64, M, 1, 1, 1, 16, 16, 0);
      pipe_barrier(PIPE_V);
    }
    vmuls(cSiluFp32, cAccFp32, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(cSiluFp32, cSiluFp32, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(cSiluFp32, cSiluFp32, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(cAccFp32, cAccFp32, cSiluFp32, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(cOutBf16, cAccFp32, rep, 1, 1, 4, 8);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t bi = validB[m];
      copy_ubuf_to_gm(convOutGm + static_cast<int64_t>(bi) * convDim + chOff, cOutBf16 + m * kHeadDim, 0, 1, 8, 0, 0);
      __gm__ bfloat16_t* csoPtr = convStateOutGm + static_cast<int64_t>(wConvSlot[bi]) * convStateStride + chOff;
      copy_ubuf_to_gm(csoPtr, cHist + mElems + m * kHeadDim, 0, 3, 8, ubStride, static_cast<uint16_t>(convStrideBlk));
    }
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  }

  SyncAllAiv(14);

  const int32_t totalHeads = B * NV;
  const int32_t baseH  = totalHeads / coreNum;
  const int32_t extraH = totalHeads % coreNum;
  const int32_t hStart = coreIdx * baseH + (coreIdx < extraH ? coreIdx : extraH);
  const int32_t hCount = baseH + (coreIdx < extraH ? 1 : 0);
  if (hCount <= 0) return;

  for (int32_t hOff = 0; hOff < hCount; hOff += 64) {
    const int32_t chunkStart = hStart + hOff;
    const int32_t safeCount = (hCount - hOff < 64) ? (hCount - hOff) : 64;
    copy_gm_to_ubuf_align_b16(aGrpBf16, aGm + chunkStart, 0, 1, static_cast<uint32_t>(safeCount * 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b16(bGrpBf16, bGm + chunkStart, 0, 1, static_cast<uint32_t>(safeCount * 2), 0, 0, 0, 0);

    int32_t vBi[64], vHv[64], vHk[64], vGrp[64], vLi[64];
    int32_t validCount = 0;
    for (int32_t i = 0; i < safeCount; ++i) {
      const int32_t hid = chunkStart + i;
      const int32_t bi = hid / NV;
      const int32_t hv = hid % NV;
      aLogGrpFp32[i] = aLogUb[hv];
      dtGrpFp32[i]   = dtBiasUb[hv];
      if (rSsmSlot[bi] < 0 || wSsmSlot[bi] < 0) {
        vector_dup(reinterpret_cast<__ubuf__ float*>(defOutBf16), 0.0f, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bi) * vWidth + static_cast<int64_t>(hv) * kHeadDim, defOutBf16, 0, 1, 8, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        continue;
      }
      const int32_t hk = hv / ratio;
      vBi[validCount] = bi;
      vHv[validCount] = hv;
      vHk[validCount] = hk;
      vGrp[validCount] = bi * NK + hk;
      vLi[validCount] = i;
      ++validCount;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32, gateTmp0, gateTmp1, ones64, twenty64);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    if (validCount == 0) {
      wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
      pipe_barrier(PIPE_ALL);
      continue;
    }

    copy_gm_to_ubuf(hBuf[0],
                    ssmStateGm + static_cast<int64_t>(rSsmSlot[vBi[0]]) * ssmStateStride +
                        static_cast<int64_t>(vHv[0]) * kSsmElems,
                    0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  float decayReg[64], betaReg[64];
  for (int32_t i = 0; i < validCount; ++i) {
    decayReg[i] = decayUb[vLi[i]];
    betaReg[i]  = betaUb[vLi[i]];
  }

  int32_t cachedQkGrp = -1;
  int32_t defCount = 0;
  int32_t defOutB[kDeferredCap], defOutHv[kDeferredCap];

  for (int32_t k = 0; k < validCount; ++k) {
    const int32_t bi = vBi[k];
    const int32_t hv = vHv[k];
    const int32_t hk = vHk[k];
    const bool loadQk = (vGrp[k] != cachedQkGrp);
    const int32_t curBuf = k & 1;
    const int32_t nextBuf = 1 - curBuf;
    const event_t curEv = static_cast<event_t>(curBuf);
    const event_t nextEv = static_cast<event_t>(nextBuf);

    if (k > 0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    if (loadQk) {
      copy_gm_to_ubuf(qkBf16,            convOutGm + static_cast<int64_t>(bi) * convDim + hk * kHeadDim, 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(qkBf16 + kHeadDim, convOutGm + static_cast<int64_t>(bi) * convDim + (NK + hk) * kHeadDim, 0, 1, 8, 0, 0);
    }
    copy_gm_to_ubuf(vBf16, convOutGm + static_cast<int64_t>(bi) * convDim + (2 * NK + hv) * kHeadDim, 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(defZBf16 + defCount * kHeadDim, zGm + static_cast<int64_t>(bi) * vWidth + static_cast<int64_t>(hv) * kHeadDim, 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    const bool hasNext = (k + 1 < validCount);
    if (hasNext) {
      if (k >= 1) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, nextEv);
        wait_flag(PIPE_V,    PIPE_MTE2, nextEv);
      }
      copy_gm_to_ubuf(hBuf[nextBuf],
                      ssmStateGm + static_cast<int64_t>(rSsmSlot[vBi[k + 1]]) * ssmStateStride +
                          static_cast<int64_t>(vHv[k + 1]) * kSsmElems,
                      0, 1, 2048, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, nextEv);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (loadQk) vconv_bf162f32(qkFp32, qkBf16, 4, 1, 1, 8, 4);
    vconv_bf162f32(vFp32, vBf16, 2, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    pipe_barrier(PIPE_V);
    if (loadQk) {
      NormalizeQkPair<Fla>(qkFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
      cachedQkGrp = vGrp[k];
    }

    wait_flag(PIPE_MTE2, PIPE_V, curEv);
    __ubuf__ float* hPtr = hBuf[curBuf];
    float decay = decayReg[k];
    float beta  = betaReg[k];
    vmuls(hPtr,        hPtr,        decay, 128, 1, 1, 8, 8);
    vmuls(hPtr + 8192, hPtr + 8192, decay, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    MatVec128<Fla>(predBuf, hPtr, qkFp32 + kHeadDim, brcKBuf, accBuf);
    vsub(deltaBuf, vFp32, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(deltaBuf, deltaBuf, beta, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    RankOneUpdate128<Fla>(hPtr, qkFp32 + kHeadDim, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE3, curEv);
    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    copy_ubuf_to_gm(ssmStateOutGm + static_cast<int64_t>(wSsmSlot[bi]) * ssmStateStride + static_cast<int64_t>(hv) * kSsmElems, hPtr, 0, 1, 2048, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, curEv);

    MatVec128<Fla>(predBuf, hPtr, qkFp32, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE2, curEv);

    defOutB[defCount] = bi;
    defOutHv[defCount] = hv;
    defCount += 1;

    if (defCount == kDeferredCap && hasNext) {
      pipe_barrier(PIPE_ALL);
      BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16, normWFp32, hBuf[curBuf], sumZeroBuf, brcNormBuf);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
      pipe_barrier(PIPE_ALL);
      defCount = 0;
    }
  }

  const int32_t lastBuf = (validCount - 1) & 1;
  const int32_t freeBuf = 1 - lastBuf;
  const event_t lastEv = static_cast<event_t>(lastBuf);
  const event_t freeEv = static_cast<event_t>(freeBuf);
  if (validCount >= 2) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, freeEv);
    wait_flag(PIPE_V,    PIPE_MTE2, freeEv);
  }
  if (defCount > 0) {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16, normWFp32, hBuf[freeBuf], sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, lastEv);
  wait_flag(PIPE_V,    PIPE_MTE2, lastEv);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID6);
  pipe_barrier(PIPE_ALL);
  }  // end hOff loop
}


// ============================================================================
// Low-Precision (FP16 / BF16) ssm_state Storage + FP32 UB Recurrence Engines
//   Uses exact same 128 KB state region with ZERO extra UB & ZERO in-place alias:
//     hFp32 : ub +      0 (64 KB) - FP32 compute buffer (PIPE_V only!)
//     in16  : ub +  65536 (32 KB) - 16-bit MTE2 prefetch buffer (EVENT_ID0)
//     out16 : ub +  98304 (32 KB) - 16-bit MTE3 store buffer (EVENT_ID1)
//   Enables 100% triple overlap: MTE2(H[h+1]) || PIPE_V(H[h]) || MTE3(H[h-1])
//   while cutting ssm_state HBM traffic in half (32 KB R + 32 KB W per head)!
// ============================================================================

template <typename A, typename B>
struct IsSameType {
  static constexpr bool value = false;
};
template <typename A>
struct IsSameType<A, A> {
  static constexpr bool value = true;
};

template <typename StateT>
__aicore__ inline void CastState16KToFp32(__ubuf__ float* dst, __ubuf__ StateT* src) {
  if constexpr (IsSameType<StateT, bfloat16_t>::value) {
    vconv_bf162f32(dst,        src,        128, 1, 1, 8, 4);
    vconv_bf162f32(dst + 8192, src + 8192, 128, 1, 1, 8, 4);
  } else {
    vconv_f162f32(dst,        src,        128, 1, 1, 8, 4);
    vconv_f162f32(dst + 8192, src + 8192, 128, 1, 1, 8, 4);
  }
}

template <typename StateT>
__aicore__ inline void CastFp32ToState16K(__ubuf__ StateT* dst, __ubuf__ float* src) {
  if constexpr (IsSameType<StateT, bfloat16_t>::value) {
    vconv_f322bf16r(dst,        src,        128, 1, 1, 4, 8);
    vconv_f322bf16r(dst + 8192, src + 8192, 128, 1, 1, 4, 8);
  } else {
    vconv_f322f16r(dst,        src,        128, 1, 1, 4, 8);
    vconv_f322f16r(dst + 8192, src + 8192, 128, 1, 1, 4, 8);
  }
}

template <bool Fla, typename StateT>
__aicore__ inline void RunUpfrontPureLowPrec(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t totalGroups = B * NK;
  const int32_t grpStart = (coreIdx * totalGroups) / coreNum;
  const int32_t G = ((coreIdx + 1) * totalGroups) / coreNum - grpStart;
  if (G <= 0) {
    return;
  }

  const int32_t b0  = grpStart / NK;
  const int32_t hk0 = grpStart % NK;
  const int32_t hv0 = hk0 * ratio;
  const int32_t totalHeads = G * ratio;
  const int32_t totalTiles = G * tilesPerGrp;
  const int32_t convTilesTotal = 2 * NK + NV;
  const int32_t convDim = convTilesTotal * kHeadDim;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = totalTiles * kHeadDim;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195840);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float*  hFp32          = reinterpret_cast<__ubuf__ float*>(ub + 0);       // 64 KB
  __ubuf__ StateT* in16           = reinterpret_cast<__ubuf__ StateT*>(ub + 65536);  // 32 KB
  __ubuf__ StateT* out16          = reinterpret_cast<__ubuf__ StateT*>(ub + 98304);  // 32 KB
  __ubuf__ float* accBuf          = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf         = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf         = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* brcDecayUb      = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* brcBetaUb       = reinterpret_cast<__ubuf__ float*>(ub + 156416);
  __ubuf__ float* predBuf         = reinterpret_cast<__ubuf__ float*>(ub + 156672);
  __ubuf__ float* deltaBuf        = reinterpret_cast<__ubuf__ float*>(ub + 157440);
  __ubuf__ float* allQkvFp32      = reinterpret_cast<__ubuf__ float*>(ub + 157952);
  __ubuf__ float* normWFp32       = reinterpret_cast<__ubuf__ float*>(ub + 164096);
  __ubuf__ bfloat16_t* normWBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164864);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 166912);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168960);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 171008);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 171072);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171136);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 171200);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 171264);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 171520);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 171776);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 172032);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 172288);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 172544);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 172800);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 173056);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 173312);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 173568);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 173824);
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 174080);

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(accBuf);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 174336);
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 186624);
  __ubuf__ float* convAccFp32      = reinterpret_cast<__ubuf__ float*>(ub + 189696);
  __ubuf__ float* convWTmp         = reinterpret_cast<__ubuf__ float*>(ub + 192768);
  __ubuf__ float* convInTmp        = brcKBuf;
  __ubuf__ float* convSiluTmp      = brcQBuf;

  // Step 0: Upfront Loads
  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, 4, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, 4, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  const int32_t flatHead0 = b0 * NV + hv0;
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b16(aGrpBf16,    aGm + flatHead0, 0, 1, static_cast<uint32_t>(totalHeads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b16(bGrpBf16,    bGm + flatHead0, 0, 1, static_cast<uint32_t>(totalHeads * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hv0,    0, 1, static_cast<uint32_t>(totalHeads * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hv0,  0, 1, static_cast<uint32_t>(totalHeads * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  copy_gm_to_ubuf(defZBf16,
                  zGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                  0, 1, static_cast<uint16_t>(totalHeads * 8), 0, 0);

  const int32_t qOff = hk0 * kHeadDim;
  const int32_t kOff = (NK + hk0) * kHeadDim;
  const int32_t vOff = (2 * NK + hv0) * kHeadDim;
  const uint16_t lenQ = static_cast<uint16_t>(G * 8);
  const uint16_t lenV = static_cast<uint16_t>(totalHeads * 8);
  const uint16_t gmStrQ = static_cast<uint16_t>((convTilesTotal - G) * 8);
  const uint16_t gmStrV = static_cast<uint16_t>((convTilesTotal - totalHeads) * 8);
  const uint16_t ubStrQ = static_cast<uint16_t>((totalTiles - G) * 8);
  const uint16_t ubStrV = static_cast<uint16_t>((2 * G) * 8);
  const int32_t ubKOff  = G * kHeadDim;
  const int32_t ubVOff  = 2 * G * kHeadDim;

  copy_gm_to_ubuf(convWBf16 + 0,      convWGm + qOff, 0, 4, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convWBf16 + ubKOff, convWGm + kOff, 0, 4, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convWBf16 + ubVOff, convWGm + vOff, 0, 4, lenV, gmStrV, ubStrV);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  const int32_t rs0 = readIdxUb[0];
  const int32_t ws0 = writeIdxUb[0];

  __gm__ bfloat16_t* csBase  = convStateGm + static_cast<int64_t>(rs0) * convStateStride;
  __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(b0) * convDim;
  copy_gm_to_ubuf(convInBf16 + 0,      csBase + qOff, 0, 3, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convInBf16 + ubKOff, csBase + kOff, 0, 3, lenQ, gmStrQ, ubStrQ);
  copy_gm_to_ubuf(convInBf16 + ubVOff, csBase + vOff, 0, 3, lenV, gmStrV, ubStrV);
  __ubuf__ bfloat16_t* row3 = convInBf16 + 3 * rowElems;
  copy_gm_to_ubuf(row3 + 0,      qkvBase + qOff, 0, 1, lenQ, 0, 0);
  copy_gm_to_ubuf(row3 + ubKOff, qkvBase + kOff, 0, 1, lenQ, 0, 0);
  copy_gm_to_ubuf(row3 + ubVOff, qkvBase + vOff, 0, 1, lenV, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  __gm__ StateT* ssmInBase  = ssmStateGm    + static_cast<int64_t>(rs0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems;
  __gm__ StateT* ssmOutBase = ssmStateOutGm + static_cast<int64_t>(ws0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems;

  // Prefetch H[0] (32 KB = 1024 blocks) into in16 while Gates + Conv1d run!
  copy_gm_to_ubuf(in16, ssmInBase, 0, 1, 1024, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  // Step 1: Gates + Conv1d + NormQK
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  vconv_bf162f32(aGrpFp32,  aGrpBf16,  1, 1, 1, 8, 4);
  vconv_bf162f32(bGrpFp32,  bGrpBf16,  1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                 gateTmp0, gateTmp1, ones64, twenty64);
  pipe_barrier(PIPE_V);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
        reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, 1);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
        reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, 1);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  for (int32_t tOff = 0; tOff < totalTiles; tOff += 6) {
    const int32_t cnt = (totalTiles - tOff) < 6 ? (totalTiles - tOff) : 6;
    const uint8_t rep = static_cast<uint8_t>(2 * cnt);
    const int32_t eOff = tOff * kHeadDim;
    vconv_bf162f32(convWTmp,  convWBf16  + eOff, rep, 1, 1, 8, 4);
    vconv_bf162f32(convInTmp, convInBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(convAccFp32, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 4; ++k) {
      vconv_bf162f32(convWTmp,  convWBf16  + k * rowElems + eOff, rep, 1, 1, 8, 4);
      vconv_bf162f32(convInTmp, convInBf16 + k * rowElems + eOff, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(convAccFp32, convWTmp, convInTmp, rep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
    vmuls(convSiluTmp, convAccFp32, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(convSiluTmp, convSiluTmp, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(convSiluTmp, convSiluTmp, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(convAccFp32, convAccFp32, convSiluTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(convOutBf16 + eOff, convAccFp32, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_bf162f32(allQkvFp32 + eOff, convOutBf16 + eOff, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

  NormalizeQkBatch(G, allQkvFp32, accBuf, sumZeroBuf, brcNormBuf);

  __ubuf__ float* allQ = allQkvFp32;
  __ubuf__ float* allK = allQkvFp32 + G * kHeadDim;
  __ubuf__ float* allV = allQkvFp32 + 2 * G * kHeadDim;

  // Step 2: Triple-Overlapped Low-Precision State Loop (in16 || hFp32 || out16)
  int32_t curG = 0;
  int32_t curR = 0;
  for (int32_t h = 0; h < totalHeads; ++h) {
    __ubuf__ float* qPtr = allQ + curG * kHeadDim;
    __ubuf__ float* kPtr = allK + curG * kHeadDim;
    __ubuf__ float* vPtr = allV + h * kHeadDim;
    if constexpr (Fla) {
      if (curR == 0) {
        Broadcast128(brcQBuf, qPtr);
        Broadcast128(brcKBuf, kPtr);
        pipe_barrier(PIPE_V);
      }
    }

    __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;

    // 1. Cast H[h] from in16 (32 KB) -> hFp32 (64 KB) and immediately prefetch H[h+1] into in16!
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastState16KToFp32<StateT>(hFp32, in16);
    pipe_barrier(PIPE_V);
    if (h + 1 < totalHeads) {
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      copy_gm_to_ubuf(in16, ssmInBase + static_cast<int64_t>(h + 1) * kSsmElems, 0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    // 2. Full FP32 recurrence on hFp32 (overlapped with H[h+1] MTE2 and H[h-1] MTE3!)
    vmul(hFp32,        hFp32,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
    vmul(hFp32 + 8192, hFp32 + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    MatVec128<Fla>(predBuf, hFp32, kPtr, brcKBuf, accBuf);

    vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    RankOneUpdate128<Fla>(hFp32, kPtr, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);

    // 3. Cast updated hFp32 -> out16 (32 KB) and launch MTE3 store (overlapped with MatVec(q)!)
    if (h > 0) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
    CastFp32ToState16K<StateT>(out16, hFp32);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(ssmOutBase + static_cast<int64_t>(h) * kSsmElems, out16, 0, 1, 1024, 0, 0);
    if (h == 0) {
      wait_flag(PIPE_V,    PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      __gm__ bfloat16_t* coBase  = convOutGm + static_cast<int64_t>(b0) * convDim;
      __gm__ bfloat16_t* csoBase = convStateOutGm + static_cast<int64_t>(ws0) * convStateStride;
      __ubuf__ bfloat16_t* saveBase = convInBf16 + rowElems;
      copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,      0, 1, lenQ, 0, 0);
      copy_ubuf_to_gm(coBase + kOff, convOutBf16 + ubKOff, 0, 1, lenQ, 0, 0);
      copy_ubuf_to_gm(coBase + vOff, convOutBf16 + ubVOff, 0, 1, lenV, 0, 0);
      copy_ubuf_to_gm(csoBase + qOff, saveBase + 0,      0, 3, lenQ, ubStrQ, gmStrQ);
      copy_ubuf_to_gm(csoBase + kOff, saveBase + ubKOff, 0, 3, lenQ, ubStrQ, gmStrQ);
      copy_ubuf_to_gm(csoBase + vOff, saveBase + ubVOff, 0, 3, lenV, ubStrV, gmStrV);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    // 4. Readout on untouched hFp32 (runs in parallel with out16 MTE3 + in16 MTE2!)
    MatVec128<Fla>(predBuf, hFp32, qPtr, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + h * kHeadDim, predBuf, 2, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    if (++curR == ratio) {
      curR = 0;
      ++curG;
    }
  }

  // Step 3: Batched RMSNorm+SiLU (overlapped with final out16 MTE3 store!)
  BatchedRmsNormSilu(totalHeads, defOutBf16, defReadoutBf16, defZBf16,
                     normWFp32, accBuf, sumZeroBuf, brcNormBuf);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * vWidth + static_cast<int64_t>(hv0) * kHeadDim,
                  defOutBf16, 0, 1, static_cast<uint16_t>(totalHeads * 8), 0, 0);

  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
}

template <bool Fla, typename StateT>
__aicore__ inline void RunMultiGrpLowPrec(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t totalGroups = B * NK;
  const int32_t grpStart = (coreIdx * totalGroups) / coreNum;
  const int32_t grpCount = ((coreIdx + 1) * totalGroups) / coreNum - grpStart;
  if (grpCount <= 0) return;
  const int32_t grpEnd = grpStart + grpCount;

  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStrideBlk = (convDim - kHeadDim) * 2 / 32;
  const int32_t convVStrideBlk = (convDim - ratio * kHeadDim) * 2 / 32;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;
  const int32_t rowElems = tilesPerGrp * kHeadDim;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195584);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float*  hFp32         = reinterpret_cast<__ubuf__ float*>(ub + 0);       // 64 KB
  __ubuf__ StateT* in16          = reinterpret_cast<__ubuf__ StateT*>(ub + 65536);  // 32 KB
  __ubuf__ StateT* out16         = reinterpret_cast<__ubuf__ StateT*>(ub + 98304);  // 32 KB
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* brcDecayUb     = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* brcBetaUb      = reinterpret_cast<__ubuf__ float*>(ub + 158208);
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 160512);
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 161024);
  __ubuf__ float* qkvFp32        = reinterpret_cast<__ubuf__ float*>(ub + 161536);

  __ubuf__ bfloat16_t* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);
  __ubuf__ bfloat16_t* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 170752);
  __ubuf__ bfloat16_t* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 176896);
  __ubuf__ float* normWFp32        = reinterpret_cast<__ubuf__ float*>(ub + 178432);
  __ubuf__ bfloat16_t* normWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 178944);

  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 179200);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 183296);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 187392);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 191488);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 191616);
  __ubuf__ float* aLogUb         = reinterpret_cast<__ubuf__ float*>(ub + 191744);
  __ubuf__ float* dtBiasUb       = reinterpret_cast<__ubuf__ float*>(ub + 192000);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 192256);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 192384);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 192512);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 192768);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 193024);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 193280);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 193536);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 193792);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 194048);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 194304);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 194560);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 194816);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 195072);
  __ubuf__ float* brcNormBuf     = gateTmp0;

  const int32_t maxGrpsPerChunk = 64 / ratio;
  for (int32_t chunkGrpStart = grpStart; chunkGrpStart < grpEnd; chunkGrpStart += maxGrpsPerChunk) {
    const int32_t chunkGrpEnd =
        (chunkGrpStart + maxGrpsPerChunk < grpEnd) ? (chunkGrpStart + maxGrpsPerChunk) : grpEnd;
    const int32_t chunkGrpCount = chunkGrpEnd - chunkGrpStart;
    const int32_t totalOwnedHeads = chunkGrpCount * ratio;
    int32_t hBi[64], hHk[64], hHv[64], hR[64];
    {
      int32_t curBi = chunkGrpStart / NK;
      int32_t curHk = chunkGrpStart % NK;
      int32_t idx = 0;
      for (int32_t g = 0; g < chunkGrpCount; ++g) {
        const int32_t hvBase = curHk * ratio;
        for (int32_t r = 0; r < ratio; ++r) {
          hBi[idx] = curBi;
          hHk[idx] = curHk;
          hHv[idx] = hvBase + r;
          hR[idx]  = r;
          ++idx;
        }
        if (++curHk == NK) { curHk = 0; ++curBi; }
      }
    }

    const int32_t b0 = hBi[0];
    const int32_t bLast = hBi[totalOwnedHeads - 1];
    const bool singleBatch = (b0 == bLast);
    const int32_t hk0 = hHk[0];
    const int32_t hv0 = hHv[0];
    const int32_t gateCount = totalOwnedHeads;
    const int32_t bSpan = bLast - b0 + 1;

  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm  + b0, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm + b0, 0, 1, static_cast<uint32_t>(bSpan * 4), 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

  const int32_t flatHead0 = b0 * NV + hv0;
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b16(aGrpBf16, aGm + flatHead0, 0, 1, static_cast<uint32_t>(gateCount * 2), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b16(bGrpBf16, bGm + flatHead0, 0, 1, static_cast<uint32_t>(gateCount * 2), 0, 0, 0, 0);
  if (singleBatch) {
    copy_gm_to_ubuf_align_b32(aLogGrpFp32, aLogGm + hv0,   0, 1, static_cast<uint32_t>(gateCount * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtGrpFp32,   dtBiasGm + hv0, 0, 1, static_cast<uint32_t>(gateCount * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  } else {
    copy_gm_to_ubuf_align_b32(aLogUb,   aLogGm,   0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(dtBiasUb, dtBiasGm, 0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  }
  IssueConvWeightLoad(convWBf16, convWGm, hk0, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
  int32_t rSlotLocal[kMaxBatch];
  int32_t wSlotLocal[kMaxBatch];
  for (int32_t j = 0; j < bSpan; ++j) {
    rSlotLocal[j] = readIdxUb[j];
    wSlotLocal[j] = writeIdxUb[j];
  }
  const int32_t rs0 = rSlotLocal[0];

  IssueConvInputLoad(convInBf16, convStateGm, qkvGm, b0, rs0, hk0, NK, ratio, tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
  set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

  const int32_t firstZCnt = totalOwnedHeads < kDeferredCap ? totalOwnedHeads : kDeferredCap;
  LoadCoalescedZ(defZBf16, zGm, hBi, hHv, 0, firstZCnt, vWidth);

  copy_gm_to_ubuf(in16,
                  ssmStateGm + static_cast<int64_t>(rs0) * ssmStateStride + static_cast<int64_t>(hv0) * kSsmElems,
                  0, 1, 1024, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  if (!singleBatch) {
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    for (int32_t i = 0; i < gateCount; ++i) {
      const int32_t hv = hHv[i];
      aLogGrpFp32[i] = aLogUb[hv];
      dtGrpFp32[i]   = dtBiasUb[hv];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
  }
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  vconv_bf162f32(aGrpFp32,  aGrpBf16,  1, 1, 1, 8, 4);
  vconv_bf162f32(bGrpFp32,  bGrpBf16,  1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32,
                 gateTmp0, gateTmp1, ones64, twenty64);
  pipe_barrier(PIPE_V);
  const uint8_t gateBrcRep = static_cast<uint8_t>((gateCount + 7) / 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcDecayUb),
        reinterpret_cast<__ubuf__ uint32_t*>(decayUb), 1, 8, gateBrcRep);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcBetaUb),
        reinterpret_cast<__ubuf__ uint32_t*>(betaUb),  1, 8, gateBrcRep);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  ComputeConvAndNorm<Fla>(convWBf16, convInBf16, convOutBf16, qkvFp32, accBuf,
                          sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf, tilesPerGrp, rowElems);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
  IssueConvStores(convOutGm, convStateOutGm, convOutBf16, convInBf16,
                  b0, wSlotLocal[0], hk0, NK, ratio, tilesPerGrp, rowElems,
                  convDim, convStateStride, convStrideBlk, convVStrideBlk);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

  int32_t defCount = 0;
  int32_t defOutB[kDeferredCap];
  int32_t defOutHv[kDeferredCap];

  for (int32_t h = 0; h < totalOwnedHeads; ++h) {
    const int32_t bi = hBi[h];
    const int32_t hv = hHv[h];
    const int32_t r  = hR[h];
    const bool hasNext = (h + 1 < totalOwnedHeads);
    const bool nextStartsNewGrp = hasNext && (r == ratio - 1);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastState16KToFp32<StateT>(hFp32, in16);
    pipe_barrier(PIPE_V);

    if (hasNext) {
      const int32_t nhk = hHk[h + 1];
      const int32_t nbi = hBi[h + 1];
      const int32_t nhv = hHv[h + 1];
      const int32_t nrs = rSlotLocal[nbi - b0];

      if (nextStartsNewGrp) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
        if (NK > 1) {
          IssueConvWeightLoad(convWBf16, convWGm, nhk, NK, ratio, tilesPerGrp, convStrideBlk, convVStrideBlk);
        }
        IssueConvInputLoad(convInBf16, convStateGm, qkvGm, nbi, nrs, nhk, NK, ratio, tilesPerGrp, rowElems, convDim, convStateStride, convStrideBlk, convVStrideBlk);
        set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      }

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      copy_gm_to_ubuf(in16,
                      ssmStateGm + static_cast<int64_t>(nrs) * ssmStateStride + static_cast<int64_t>(nhv) * kSsmElems,
                      0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    __ubuf__ float* qPtr = qkvFp32;
    __ubuf__ float* kPtr = qkvFp32 + kHeadDim;
    __ubuf__ float* vPtr = qkvFp32 + (2 + r) * kHeadDim;
    __ubuf__ float* brcDecayH = brcDecayUb + h * 8;
    __ubuf__ float* brcBetaH  = brcBetaUb  + h * 8;
    __gm__ StateT* ssmOutBase = ssmStateOutGm +
        static_cast<int64_t>(wSlotLocal[bi - b0]) * ssmStateStride +
        static_cast<int64_t>(hv) * kSsmElems;

    vmul(hFp32,        hFp32,        brcDecayH, 128, 1, 1, 0, 8, 8, 0);
    vmul(hFp32 + 8192, hFp32 + 8192, brcDecayH, 128, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    MatVec128<Fla>(predBuf, hFp32, kPtr, brcKBuf, accBuf);

    vsub(deltaBuf, vPtr, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(deltaBuf, deltaBuf, brcBetaH, 2, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    RankOneUpdate128<Fla>(hFp32, kPtr, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);

    if (h > 0) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
    CastFp32ToState16K<StateT>(out16, hFp32);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(ssmOutBase, out16, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    MatVec128<Fla>(predBuf, hFp32, qPtr, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    defOutB[defCount]  = bi;
    defOutHv[defCount] = hv;
    defCount += 1;

    if (nextStartsNewGrp) {
      const int32_t nhk = hHk[h + 1];
      const int32_t nbi = hBi[h + 1];
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      ComputeConvAndNorm<Fla>(convWBf16, convInBf16, convOutBf16, qkvFp32, accBuf,
                              sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf, tilesPerGrp, rowElems);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
      IssueConvStores(convOutGm, convStateOutGm, convOutBf16, convInBf16,
                      nbi, wSlotLocal[nbi - b0], nhk, NK, ratio, tilesPerGrp, rowElems,
                      convDim, convStateStride, convStrideBlk, convVStrideBlk);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }

    if (defCount == kDeferredCap && hasNext) {
      BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16,
                         normWFp32, hFp32, sumZeroBuf, brcNormBuf);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      defCount = 0;
      const int32_t rem = totalOwnedHeads - (h + 1);
      const int32_t zCnt = rem < kDeferredCap ? rem : kDeferredCap;
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      LoadCoalescedZ(defZBf16, zGm, hBi, hHv, h + 1, zCnt, vWidth);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }
  }

  if (defCount > 0) {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16,
                       normWFp32, hFp32, sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
  }
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID2);
  pipe_barrier(PIPE_ALL);
  }  // end chunkGrpStart loop
}

template <bool Fla, typename StateT>
__aicore__ inline void RunSplitIndicesLowPrec(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* readIdxGm,
    __gm__ int32_t* writeIdxGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t coreIdx = static_cast<int32_t>(get_block_idx());
  const int32_t coreNum = static_cast<int32_t>(get_block_num());
  const int32_t ratio = NV / NK;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convTiles = convDim / kHeadDim;
  const int32_t convStrideBlk = (convDim - kHeadDim) * 2 / 32;
  const int32_t convStateStride = 3 * convDim;
  const int32_t ssmStateStride = NV * kSsmElems;
  const int32_t vWidth = NV * kHeadDim;

  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 195584);
  __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubBuf.Get<uint8_t>().GetPhyAddr());

  __ubuf__ float*  hFp32         = reinterpret_cast<__ubuf__ float*>(ub + 0);       // 64 KB
  __ubuf__ StateT* in16          = reinterpret_cast<__ubuf__ StateT*>(ub + 65536);  // 32 KB
  __ubuf__ StateT* out16         = reinterpret_cast<__ubuf__ StateT*>(ub + 98304);  // 32 KB
  __ubuf__ float* accBuf         = reinterpret_cast<__ubuf__ float*>(ub + 131328);
  __ubuf__ float* brcKBuf        = reinterpret_cast<__ubuf__ float*>(ub + 147968);
  __ubuf__ float* brcQBuf        = reinterpret_cast<__ubuf__ float*>(ub + 152064);
  __ubuf__ float* qkFp32         = reinterpret_cast<__ubuf__ float*>(ub + 156160);
  __ubuf__ float* vFp32          = reinterpret_cast<__ubuf__ float*>(ub + 157184);
  __ubuf__ float* predBuf        = reinterpret_cast<__ubuf__ float*>(ub + 157696);
  __ubuf__ float* deltaBuf       = reinterpret_cast<__ubuf__ float*>(ub + 158464);
  __ubuf__ bfloat16_t* qkBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 158976);
  __ubuf__ bfloat16_t* vBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 159488);
  __ubuf__ float* normWFp32      = reinterpret_cast<__ubuf__ float*>(ub + 159744);
  __ubuf__ bfloat16_t* normWBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 160256);
  __ubuf__ bfloat16_t* defReadoutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 160512);
  __ubuf__ bfloat16_t* defZBf16       = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 164608);
  __ubuf__ bfloat16_t* defOutBf16     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 168704);

  __ubuf__ int32_t* readIdxUb    = reinterpret_cast<__ubuf__ int32_t*>(ub + 172800);
  __ubuf__ int32_t* writeIdxUb   = reinterpret_cast<__ubuf__ int32_t*>(ub + 173056);
  __ubuf__ float* aLogUb         = reinterpret_cast<__ubuf__ float*>(ub + 173312);
  __ubuf__ float* dtBiasUb       = reinterpret_cast<__ubuf__ float*>(ub + 173568);
  __ubuf__ bfloat16_t* aGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 173824);
  __ubuf__ bfloat16_t* bGrpBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 173952);
  __ubuf__ float* aGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 174080);
  __ubuf__ float* bGrpFp32       = reinterpret_cast<__ubuf__ float*>(ub + 174336);
  __ubuf__ float* aLogGrpFp32    = reinterpret_cast<__ubuf__ float*>(ub + 174592);
  __ubuf__ float* dtGrpFp32      = reinterpret_cast<__ubuf__ float*>(ub + 174848);
  __ubuf__ float* decayUb        = reinterpret_cast<__ubuf__ float*>(ub + 175104);
  __ubuf__ float* betaUb         = reinterpret_cast<__ubuf__ float*>(ub + 175360);
  __ubuf__ float* gateTmp0       = reinterpret_cast<__ubuf__ float*>(ub + 175616);
  __ubuf__ float* gateTmp1       = reinterpret_cast<__ubuf__ float*>(ub + 175872);
  __ubuf__ float* ones64         = reinterpret_cast<__ubuf__ float*>(ub + 176128);
  __ubuf__ float* twenty64       = reinterpret_cast<__ubuf__ float*>(ub + 176384);
  __ubuf__ float* sumZeroBuf     = reinterpret_cast<__ubuf__ float*>(ub + 176640);
  __ubuf__ float* brcNormBuf     = reinterpret_cast<__ubuf__ float*>(ub + 176896);

  copy_gm_to_ubuf_align_b32(readIdxUb,  readIdxGm,  0, 1, static_cast<uint32_t>(B * 8),  0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(writeIdxUb, writeIdxGm, 0, 1, static_cast<uint32_t>(B * 8),  0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(aLogUb,     aLogGm,     0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtBiasUb,   dtBiasGm,   0, 1, static_cast<uint32_t>(NV * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf(normWBf16, normWGm, 0, 1, 8, 0, 0);

  vector_dup(ones64,     1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64,   20.0f, 1, 1, 1, 8, 8);
  vector_dup(sumZeroBuf, 0.0f,  1, 1, 1, 8, 8);

  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  vconv_bf162f32(normWFp32, normWBf16, 2, 1, 1, 8, 4);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

  int32_t rConvSlot[kMaxBatch], wConvSlot[kMaxBatch];
  int32_t rSsmSlot[kMaxBatch],  wSsmSlot[kMaxBatch];
  for (int32_t bi = 0; bi < B; ++bi) {
    rConvSlot[bi] = readIdxUb[bi * 2];
    wConvSlot[bi] = writeIdxUb[bi * 2];
    rSsmSlot[bi]  = readIdxUb[bi * 2 + 1];
    wSsmSlot[bi]  = writeIdxUb[bi * 2 + 1];
  }

  int32_t batchSplits = 1;
  if (B > 1 && convTiles < coreNum) {
    batchSplits = (coreNum + convTiles - 1) / convTiles;
    if (batchSplits > B) batchSplits = B;
    if (convTiles == 32 && coreNum == 48 && B >= 3) batchSplits = 3;
    else if (convTiles == 16 && coreNum == 48 && B >= 3) batchSplits = 3;
  }
  const int32_t totalConvTasks = convTiles * batchSplits;

  __ubuf__ bfloat16_t* cWBf16    = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 0);
  __ubuf__ float*      cWFp32    = reinterpret_cast<__ubuf__ float*>(ub + 1024);
  __ubuf__ bfloat16_t* cHist     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4096);
  __ubuf__ bfloat16_t* cOutBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 36864);
  __ubuf__ float*      cAccFp32  = reinterpret_cast<__ubuf__ float*>(ub + 65536);
  __ubuf__ float*      cInFp32   = reinterpret_cast<__ubuf__ float*>(ub + 81920);
  __ubuf__ float*      cSiluFp32 = reinterpret_cast<__ubuf__ float*>(ub + 98304);

  int32_t lastConvTile = -1;
  for (int32_t task = coreIdx; task < totalConvTasks; task += coreNum) {
    const int32_t cTile = task / batchSplits;
    const int32_t sIdx  = task % batchSplits;
    const int32_t bPerS = B / batchSplits;
    const int32_t bRem  = B % batchSplits;
    const int32_t bStart = sIdx * bPerS + (sIdx < bRem ? sIdx : bRem);
    const int32_t bEnd   = bStart + bPerS + (sIdx < bRem ? 1 : 0);
    const int32_t chOff  = cTile * kHeadDim;

    int32_t validB[kMaxBatch];
    int32_t M = 0;
    for (int32_t bi = bStart; bi < bEnd; ++bi) {
      if (rConvSlot[bi] < 0 || wConvSlot[bi] < 0) continue;
      validB[M++] = bi;
    }
    if (M == 0) continue;

    const int32_t mElems = M * kHeadDim;
    const uint16_t ubStride = static_cast<uint16_t>((M - 1) * 8);
    if (cTile != lastConvTile) {
      copy_gm_to_ubuf(cWBf16, convWGm + chOff, 0, 4, 8, static_cast<uint16_t>(convStrideBlk), 0);
    }
    for (int32_t m = 0; m < M; ++m) {
      const int32_t bi = validB[m];
      __gm__ bfloat16_t* csPtr = convStateGm + static_cast<int64_t>(rConvSlot[bi]) * convStateStride + chOff;
      copy_gm_to_ubuf(cHist + m * kHeadDim, csPtr, 0, 3, 8, static_cast<uint16_t>(convStrideBlk), ubStride);
      copy_gm_to_ubuf(cHist + 3 * mElems + m * kHeadDim, qkvGm + static_cast<int64_t>(bi) * convDim + chOff, 0, 1, 8, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (cTile != lastConvTile) {
      vconv_bf162f32(cWFp32, cWBf16, 8, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      lastConvTile = cTile;
    }
    const uint8_t rep = static_cast<uint8_t>(2 * M);
    vconv_bf162f32(cInFp32, cHist, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmul(cAccFp32,      cInFp32,      cWFp32,      M, 1, 1, 1, 16, 16, 0);
    vmul(cAccFp32 + 64, cInFp32 + 64, cWFp32 + 64, M, 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);
    for (int32_t k = 1; k < 4; ++k) {
      vconv_bf162f32(cInFp32, cHist + k * mElems, rep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vmla(cAccFp32,      cInFp32,      cWFp32 + k * 128,      M, 1, 1, 1, 16, 16, 0);
      vmla(cAccFp32 + 64, cInFp32 + 64, cWFp32 + k * 128 + 64, M, 1, 1, 1, 16, 16, 0);
      pipe_barrier(PIPE_V);
    }
    vmuls(cSiluFp32, cAccFp32, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(cSiluFp32, cSiluFp32, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(cSiluFp32, cSiluFp32, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(cAccFp32, cAccFp32, cSiluFp32, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(cOutBf16, cAccFp32, rep, 1, 1, 4, 8);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t bi = validB[m];
      copy_ubuf_to_gm(convOutGm + static_cast<int64_t>(bi) * convDim + chOff, cOutBf16 + m * kHeadDim, 0, 1, 8, 0, 0);
      __gm__ bfloat16_t* csoPtr = convStateOutGm + static_cast<int64_t>(wConvSlot[bi]) * convStateStride + chOff;
      copy_ubuf_to_gm(csoPtr, cHist + mElems + m * kHeadDim, 0, 3, 8, ubStride, static_cast<uint16_t>(convStrideBlk));
    }
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  }

  SyncAllAiv(14);

  const int32_t totalHeads = B * NV;
  const int32_t baseH  = totalHeads / coreNum;
  const int32_t extraH = totalHeads % coreNum;
  const int32_t hStart = coreIdx * baseH + (coreIdx < extraH ? coreIdx : extraH);
  const int32_t hCount = baseH + (coreIdx < extraH ? 1 : 0);
  if (hCount <= 0) return;

  for (int32_t hOff = 0; hOff < hCount; hOff += 64) {
    const int32_t chunkStart = hStart + hOff;
    const int32_t safeCount = (hCount - hOff < 64) ? (hCount - hOff) : 64;
    copy_gm_to_ubuf_align_b16(aGrpBf16, aGm + chunkStart, 0, 1, static_cast<uint32_t>(safeCount * 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b16(bGrpBf16, bGm + chunkStart, 0, 1, static_cast<uint32_t>(safeCount * 2), 0, 0, 0, 0);

    int32_t vBi[64], vHv[64], vHk[64], vGrp[64], vLi[64];
    int32_t validCount = 0;
    for (int32_t i = 0; i < safeCount; ++i) {
      const int32_t hid = chunkStart + i;
      const int32_t bi = hid / NV;
      const int32_t hv = hid % NV;
      aLogGrpFp32[i] = aLogUb[hv];
      dtGrpFp32[i]   = dtBiasUb[hv];
      if (rSsmSlot[bi] < 0 || wSsmSlot[bi] < 0) {
        vector_dup(reinterpret_cast<__ubuf__ float*>(defOutBf16), 0.0f, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bi) * vWidth + static_cast<int64_t>(hv) * kHeadDim, defOutBf16, 0, 1, 8, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        continue;
      }
      const int32_t hk = hv / ratio;
      vBi[validCount] = bi;
      vHv[validCount] = hv;
      vHk[validCount] = hk;
      vGrp[validCount] = bi * NK + hk;
      vLi[validCount] = i;
      ++validCount;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vconv_bf162f32(aGrpFp32, aGrpBf16, 1, 1, 1, 8, 4);
    vconv_bf162f32(bGrpFp32, bGrpBf16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    ComputeGates64(decayUb, betaUb, aGrpFp32, bGrpFp32, aLogGrpFp32, dtGrpFp32, gateTmp0, gateTmp1, ones64, twenty64);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    if (validCount == 0) {
      wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
      pipe_barrier(PIPE_ALL);
      continue;
    }

    copy_gm_to_ubuf(in16,
                    ssmStateGm + static_cast<int64_t>(rSsmSlot[vBi[0]]) * ssmStateStride +
                        static_cast<int64_t>(vHv[0]) * kSsmElems,
                    0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  float decayReg[64], betaReg[64];
  for (int32_t i = 0; i < validCount; ++i) {
    decayReg[i] = decayUb[vLi[i]];
    betaReg[i]  = betaUb[vLi[i]];
  }

  int32_t cachedQkGrp = -1;
  int32_t defCount = 0;
  int32_t defOutB[kDeferredCap], defOutHv[kDeferredCap];

  for (int32_t k = 0; k < validCount; ++k) {
    const int32_t bi = vBi[k];
    const int32_t hv = vHv[k];
    const int32_t hk = vHk[k];
    const bool loadQk = (vGrp[k] != cachedQkGrp);
    const bool hasNext = (k + 1 < validCount);

    if (k > 0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    if (loadQk) {
      copy_gm_to_ubuf(qkBf16,            convOutGm + static_cast<int64_t>(bi) * convDim + hk * kHeadDim, 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(qkBf16 + kHeadDim, convOutGm + static_cast<int64_t>(bi) * convDim + (NK + hk) * kHeadDim, 0, 1, 8, 0, 0);
    }
    copy_gm_to_ubuf(vBf16, convOutGm + static_cast<int64_t>(bi) * convDim + (2 * NK + hv) * kHeadDim, 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(defZBf16 + defCount * kHeadDim, zGm + static_cast<int64_t>(bi) * vWidth + static_cast<int64_t>(hv) * kHeadDim, 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (loadQk) vconv_bf162f32(qkFp32, qkBf16, 4, 1, 1, 8, 4);
    vconv_bf162f32(vFp32, vBf16, 2, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    pipe_barrier(PIPE_V);
    if (loadQk) {
      NormalizeQkPair<Fla>(qkFp32, accBuf, sumZeroBuf, brcNormBuf, brcQBuf, brcKBuf);
      cachedQkGrp = vGrp[k];
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastState16KToFp32<StateT>(hFp32, in16);
    pipe_barrier(PIPE_V);
    if (hasNext) {
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      copy_gm_to_ubuf(in16,
                      ssmStateGm + static_cast<int64_t>(rSsmSlot[vBi[k + 1]]) * ssmStateStride +
                          static_cast<int64_t>(vHv[k + 1]) * kSsmElems,
                      0, 1, 1024, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    float decay = decayReg[k];
    float beta  = betaReg[k];
    vmuls(hFp32,        hFp32,        decay, 128, 1, 1, 8, 8);
    vmuls(hFp32 + 8192, hFp32 + 8192, decay, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    MatVec128<Fla>(predBuf, hFp32, qkFp32 + kHeadDim, brcKBuf, accBuf);
    vsub(deltaBuf, vFp32, predBuf, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(deltaBuf, deltaBuf, beta, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    RankOneUpdate128<Fla>(hFp32, qkFp32 + kHeadDim, deltaBuf, brcKBuf, brcQBuf);
    pipe_barrier(PIPE_V);

    if (k > 0) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
    CastFp32ToState16K<StateT>(out16, hFp32);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(ssmStateOutGm + static_cast<int64_t>(wSsmSlot[bi]) * ssmStateStride + static_cast<int64_t>(hv) * kSsmElems, out16, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    MatVec128<Fla>(predBuf, hFp32, qkFp32, brcQBuf, accBuf);
    vconv_f322bf16r(defReadoutBf16 + defCount * kHeadDim, predBuf, 2, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    defOutB[defCount] = bi;
    defOutHv[defCount] = hv;
    defCount += 1;

    if (defCount == kDeferredCap && hasNext) {
      BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16, normWFp32, hFp32, sumZeroBuf, brcNormBuf);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
      StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
      defCount = 0;
    }
  }

  if (defCount > 0) {
    BatchedRmsNormSilu(defCount, defOutBf16, defReadoutBf16, defZBf16, normWFp32, hFp32, sumZeroBuf, brcNormBuf);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    StoreCoalescedOut(outGm, defOutBf16, defOutB, defOutHv, defCount, vWidth);
  }
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_V,    PIPE_MTE2, EVENT_ID6);
  pipe_barrier(PIPE_ALL);
  }  // end hOff loop
}

}  // namespace mega_gdn_opt

#endif  // MEGA_GDN_DECODE_OPT_KERNEL_H_
