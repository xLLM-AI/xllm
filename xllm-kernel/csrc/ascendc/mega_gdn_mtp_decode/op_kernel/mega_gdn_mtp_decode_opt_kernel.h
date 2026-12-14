#ifndef MEGA_GDN_MTP_DECODE_OPT_KERNEL_H_
#define MEGA_GDN_MTP_DECODE_OPT_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"

namespace mega_gdn_mtp_opt {

constexpr int32_t kHeadDim = 128;
constexpr int32_t kSsmElems = 128 * 128;  // 16384 floats = 64 KB
constexpr int32_t kMaxS = 17;

// ============================================================================
// Bank-Deconflicted UB Layout v3 (Total 196,608 B == 192 KB)
//   hBuf0      : %1024 ==   0 (Bank 0)
//   hBuf1      : %1024 == 256 (Bank 8)
//   accBuf     : %1024 == 512 (Bank 16, zero conflict with BOTH hBuf0 & hBuf1)
//   deltaForH1 : %1024 == 512 (Bank 16, zero conflict with hBuf1)
//   deltaForH0 : %1024 == 256 (Bank 8,  zero conflict with hBuf0)
//   brcVec     : %1024 == 768 (Bank 24)
// ============================================================================
constexpr int32_t kUbH0         = 0;       // 65,536 B (Bank 0)
constexpr int32_t kUbH1         = 65792;   // 65,536 B (Bank 8),  ends 131,328
constexpr int32_t kUbAcc        = 131584;  // 16,384 B (Bank 16), ends 147,968
constexpr int32_t kUbDeltaH1    = 147968;  //    512 B (Bank 16), ends 148,480
constexpr int32_t kUbDeltaH0    = 148736;  //    512 B (Bank 8),  ends 149,248
constexpr int32_t kUbBrcVec     = 149248;  //  4,096 B (Bank 24), ends 153,344
constexpr int32_t kUbPred       = 153344;  //    512 B (Bank 24), ends 153,856
constexpr int32_t kUbNormW      = 153856;  //    512 B, ends 154,368
constexpr int32_t kUbExpALog    = 154368;  //    256 B (64 f32), ends 154,624
constexpr int32_t kUbDtBias     = 154624;  //    256 B (64 f32), ends 154,880
constexpr int32_t kUbOnes64     = 154880;  //    256 B, ends 155,136
constexpr int32_t kUbTwenty64   = 155136;  //    256 B, ends 155,392

// Gate & Norm scratch (3,712 B: 155,392 .. 159,104)
constexpr int32_t kUbAPackBf16  = 155392;
constexpr int32_t kUbBPackBf16  = 155520;
constexpr int32_t kUbRoundBf16  = 155648;
constexpr int32_t kUbAPackFp32  = 155776;
constexpr int32_t kUbBPackFp32  = 156032;
constexpr int32_t kUbExpAPack   = 156288;
constexpr int32_t kUbDtPack     = 156544;
constexpr int32_t kUbDecayFp32  = 156800;
constexpr int32_t kUbBetaFp32   = 157056;
constexpr int32_t kUbGateTmp0   = 157312;
constexpr int32_t kUbGateTmp1   = 157568;
constexpr int32_t kUbRmsSum     = 157824;
constexpr int32_t kUbBrcRms     = 158080;  // 1024 B, ends 159,104

// Per-head S-token caches (up to S=18)
constexpr int32_t kUbZCache     = 159104;  // 4,608 B, ends 163,712
constexpr int32_t kUbRoCache    = 163712;  // 4,608 B, ends 168,320
constexpr int32_t kUbOutCache   = 168320;  // 4,608 B, ends 172,928

// Q/K/V cache region (23,680 B: 172,928 .. 196,608 == 192 KB)
constexpr int32_t kUbQkRegion     = 172928;
constexpr int32_t kUbQkRegionSize = 23680;
constexpr int32_t kUbQDyn         = 172928;
constexpr int32_t kUbKDyn         = 181632;
constexpr int32_t kUbVDyn         = 190336;

static_assert(kUbQkRegion + kUbQkRegionSize <= 192 * 1024, "UB layout exceeds 192 KB!");
static_assert((kUbH0 % 1024) == 0 && (kUbH1 % 1024) == 256 && (kUbAcc % 1024) == 512);
static_assert((kUbDeltaH0 % 1024) == 256 && (kUbDeltaH1 % 1024) == 512 && (kUbBrcVec % 1024) == 768);

__aicore__ inline void SyncAllAiv(uint16_t flagId = 14) {
  pipe_barrier(PIPE_ALL);
  const uint16_t msg = static_cast<uint16_t>(0x1u + ((flagId & 0xfu) << 8));
  ffts_cross_core_sync(PIPE_MTE3, msg);
  wait_flag_dev(flagId);
}

// ============================================================================
// Core Davinci V220 Vector Primitives
// ============================================================================

__aicore__ inline void Broadcast128(__ubuf__ float* dst, __ubuf__ float* src) {
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst),
        reinterpret_cast<__ubuf__ uint32_t*>(src),
        1, 8, 16);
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

template <bool ApplyQScale>
__aicore__ inline void NormalizeQkRows(int32_t M,
                                       __ubuf__ float* rowsPtr,
                                       __ubuf__ float* tmpPtr,
                                       __ubuf__ float* sumPtr,
                                       __ubuf__ float* brcNormPtr) {
  vmul(tmpPtr, rowsPtr, rowsPtr, static_cast<uint8_t>(2 * M), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(tmpPtr, tmpPtr, tmpPtr + 64, static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 16);
  pipe_barrier(PIPE_V);
  vcadd(sumPtr, tmpPtr, static_cast<uint8_t>(M), 1, 1, 16, 0);
  pipe_barrier(PIPE_V);
  vadds(sumPtr, sumPtr, 1.0e-6f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsqrt(sumPtr, sumPtr, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  const uint8_t brcRep = static_cast<uint8_t>((M + 7) / 8);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcNormPtr),
        reinterpret_cast<__ubuf__ uint32_t*>(sumPtr),
        1, 8, brcRep);
  pipe_barrier(PIPE_V);
  vdiv(rowsPtr,      rowsPtr,      brcNormPtr, static_cast<uint8_t>(M), 1, 1, 0, 16, 16, 1);
  vdiv(rowsPtr + 64, rowsPtr + 64, brcNormPtr, static_cast<uint8_t>(M), 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);
  if constexpr (ApplyQScale) {
    vmuls(rowsPtr, rowsPtr, 0.0883883461356163f, static_cast<uint8_t>(2 * M), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
}

__aicore__ inline void ComputeGates64MtpToRegs(int32_t N,
                                               float* decayReg,
                                               float* betaReg) {
  auto* aPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAPackBf16);
  auto* bPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBPackBf16);
  auto* roundBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoundBf16);
  auto* aPackFp32 = reinterpret_cast<__ubuf__ float*>(kUbAPackFp32);
  auto* bPackFp32 = reinterpret_cast<__ubuf__ float*>(kUbBPackFp32);
  auto* expAPack  = reinterpret_cast<__ubuf__ float*>(kUbExpAPack);
  auto* dtPack    = reinterpret_cast<__ubuf__ float*>(kUbDtPack);
  auto* decayFp32 = reinterpret_cast<__ubuf__ float*>(kUbDecayFp32);
  auto* betaFp32  = reinterpret_cast<__ubuf__ float*>(kUbBetaFp32);
  auto* tmp0      = reinterpret_cast<__ubuf__ float*>(kUbGateTmp0);
  auto* tmp1      = reinterpret_cast<__ubuf__ float*>(kUbGateTmp1);
  auto* ones64    = reinterpret_cast<__ubuf__ float*>(kUbOnes64);
  auto* twenty64  = reinterpret_cast<__ubuf__ float*>(kUbTwenty64);

  set_flag(PIPE_S, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

  vconv_bf162f32(aPackFp32, aPackBf16, 1, 1, 1, 8, 4);
  vconv_bf162f32(bPackFp32, bPackBf16, 1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  vadd(tmp1, aPackFp32, dtPack, 1, 1, 1, 1, 8, 8, 8);
  vmuls(tmp0, bPackFp32, -1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vmin(decayFp32, tmp1, twenty64, 1, 1, 1, 1, 8, 8, 8);
  vexp(tmp0, tmp0, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vexp(decayFp32, decayFp32, 1, 1, 1, 8, 8);
  vadds(tmp0, tmp0, 1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  vadds(decayFp32, decayFp32, 1.0f, 1, 1, 1, 8, 8);
  vdiv(betaFp32, ones64, tmp0, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vln(decayFp32, decayFp32, 1, 1, 1, 8, 8);
  vconv_f322bf16r(roundBf16, betaFp32, 1, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);

  vmax(tmp1, tmp1, decayFp32, 1, 1, 1, 1, 8, 8, 8);
  vconv_bf162f32(betaFp32, roundBf16, 1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  vmul(decayFp32, tmp1, expAPack, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(decayFp32, decayFp32, -1.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(roundBf16, decayFp32, 1, 1, 1, 4, 8);
  pipe_barrier(PIPE_V);
  vconv_bf162f32(decayFp32, roundBf16, 1, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  vexp(decayFp32, decayFp32, 1, 1, 1, 8, 8);

  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  for (int32_t i = 0; i < N; ++i) {
    decayReg[i] = decayFp32[i];
    betaReg[i]  = betaFp32[i];
  }
}

__aicore__ inline void PrecomputeGatesViaMte2(
    int32_t headCount,
    int32_t S,
    int32_t NV,
    const int32_t* headB,
    const int32_t* headHv,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* bGm,
    float* decayOut,
    float* betaOut) {
  auto* aUb       = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
  auto* bUb       = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 2304);
  auto* aPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAPackBf16);
  auto* bPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBPackBf16);
  auto* expAPack  = reinterpret_cast<__ubuf__ float*>(kUbExpAPack);
  auto* dtPack    = reinterpret_cast<__ubuf__ float*>(kUbDtPack);
  auto* expALog   = reinterpret_cast<__ubuf__ float*>(kUbExpALog);
  auto* dtBias    = reinterpret_cast<__ubuf__ float*>(kUbDtBias);

  const int32_t maxHeadsPerChunk = 64 / S;
  int32_t loadedBatch = -1;

  for (int32_t h0 = 0; h0 < headCount; h0 += maxHeadsPerChunk) {
    const int32_t hc = (headCount - h0 < maxHeadsPerChunk) ? (headCount - h0) : maxHeadsPerChunk;
    int32_t p = 0;
    for (int32_t hi = 0; hi < hc; ++hi) {
      const int32_t bIdx = headB[h0 + hi];
      const int32_t hv   = headHv[h0 + hi];
      if (bIdx != loadedBatch) {
        const int64_t elemStart = static_cast<int64_t>(bIdx) * S * NV;
        const uint32_t copyBytes = static_cast<uint32_t>(S * NV * 2);
        copy_gm_to_ubuf_align_b16(aUb, aGm + elemStart, 0, 1, copyBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(bUb, bGm + elemStart, 0, 1, copyBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        loadedBatch = bIdx;
      }
      const float expAVal = expALog[hv];
      const float dtVal   = dtBias[hv];
      for (int32_t t = 0; t < S; ++t) {
        const int32_t off = t * NV + hv;
        aPackBf16[p] = aUb[off];
        bPackBf16[p] = bUb[off];
        expAPack[p]  = expAVal;
        dtPack[p]    = dtVal;
        ++p;
      }
    }
    ComputeGates64MtpToRegs(p, decayOut + h0 * S, betaOut + h0 * S);
  }
}

__aicore__ inline void BatchedRmsNormSiluMtp(int32_t S, __ubuf__ bfloat16_t* zAll = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache)) {
  auto* roAll  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache);
  auto* outAll = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
  auto* normW  = reinterpret_cast<__ubuf__ float*>(kUbNormW);
  auto* work   = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  auto* rmsBuf = reinterpret_cast<__ubuf__ float*>(kUbRmsSum);
  auto* brcRms = reinterpret_cast<__ubuf__ float*>(kUbBrcRms);

  for (int32_t off = 0; off < S; off += 10) {
    const int32_t M = (S - off < 10) ? (S - off) : 10;
    const uint8_t rep2M = static_cast<uint8_t>(2 * M);
    __ubuf__ float* xFp32   = work;
    __ubuf__ float* zFp32   = work + M * 128;
    __ubuf__ float* tmpFp32 = work + 2 * M * 128;

    vconv_bf162f32(xFp32, roAll + off * 128, rep2M, 1, 1, 8, 4);
    vconv_bf162f32(zFp32, zAll  + off * 128, rep2M, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    vmul(tmpFp32, xFp32, xFp32, rep2M, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tmpFp32, tmpFp32, tmpFp32 + 64, static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 16);
    pipe_barrier(PIPE_V);
    vcadd(rmsBuf, tmpFp32, static_cast<uint8_t>(M), 1, 1, 16, 0);
    pipe_barrier(PIPE_V);

    vmuls(rmsBuf, rmsBuf, 1.0f / 128.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(rmsBuf, rmsBuf, 1.0e-6f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(rmsBuf, rmsBuf, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint8_t brcRep = static_cast<uint8_t>((M + 7) / 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcRms),
          reinterpret_cast<__ubuf__ uint32_t*>(rmsBuf), 1, 8, brcRep);
    pipe_barrier(PIPE_V);

    vdiv(xFp32,      xFp32,      brcRms, static_cast<uint8_t>(M), 1, 1, 0, 16, 16, 1);
    vdiv(xFp32 + 64, xFp32 + 64, brcRms, static_cast<uint8_t>(M), 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);

    vmul(xFp32,      xFp32,      normW,      static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 0);
    vmul(xFp32 + 64, xFp32 + 64, normW + 64, static_cast<uint8_t>(M), 1, 1, 1, 16, 16, 0);
    vmuls(tmpFp32, zFp32, -1.0f, rep2M, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(tmpFp32, tmpFp32, rep2M, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(tmpFp32, tmpFp32, 1.0f, rep2M, 1, 1, 8, 8);
    vmul(xFp32, xFp32, zFp32, rep2M, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(xFp32, xFp32, tmpFp32, rep2M, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(outAll + off * 128, xFp32, rep2M, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
  }
}

__aicore__ inline void InitStaticParams(__gm__ bfloat16_t* normWGm,
                                        __gm__ float* aLogGm,
                                        __gm__ float* dtBiasGm,
                                        int32_t NV) {
  auto* normWTmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
  auto* normW    = reinterpret_cast<__ubuf__ float*>(kUbNormW);
  auto* expALog  = reinterpret_cast<__ubuf__ float*>(kUbExpALog);
  auto* dtBias   = reinterpret_cast<__ubuf__ float*>(kUbDtBias);
  auto* ones64   = reinterpret_cast<__ubuf__ float*>(kUbOnes64);
  auto* twenty64 = reinterpret_cast<__ubuf__ float*>(kUbTwenty64);

  const uint32_t nvBytes = static_cast<uint32_t>(NV * 4);
  copy_gm_to_ubuf(normWTmp, normWGm, 0, 1, 8, 0, 0);
  copy_gm_to_ubuf_align_b32(expALog, aLogGm,   0, 1, nvBytes, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(dtBias,  dtBiasGm, 0, 1, nvBytes, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  vector_dup(ones64,   1.0f,  1, 1, 1, 8, 8);
  vector_dup(twenty64, 20.0f, 1, 1, 1, 8, 8);

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  vconv_bf162f32(normW, normWTmp, 2, 1, 1, 8, 4);
  vexp(expALog, expALog, 1, 1, 1, 8, 8);
  set_flag(PIPE_V, PIPE_S, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  pipe_barrier(PIPE_V);
}

// ============================================================================
// OPT V3 WINNING INNER ENGINE (Arm 3 + Deferred MTE3 Wait + Overlapped BrcQ + Fused Delta):
//   1. pred_raw = hSrc^T * k_t            (does NOT touch hDst -> MTE3 drains in parallel!)
//   2. delta    = (v_t - decay * pred_raw) * beta   (fused vaxpy(-decay) + vmuls(beta))
//   3. wait_flag(PIPE_MTE3, PIPE_V, dstEv)  <-- DEFERRED until right before writing hDst!
//   4. hDst     = k_t * delta^T (vmul) + decay * hSrc (vaxpy)  <-- ZERO vmla, 2-read/1-write!
//      + overlapped Broadcast128(brcVec, qRow) during vaxpy!
//   5. Immediately launch MTE3 checkpoint store of hDst + MTE2 next-head prefetch on last token!
//   6. ro_t     = hDst^T * q_t            (overlaps with MTE3 store of hDst!)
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
__aicore__ inline void LoadState16K(__ubuf__ float* dstFp32Buf, __gm__ StateT* srcGm) {
  if constexpr (IsSameType<StateT, float>::value) {
    copy_gm_to_ubuf(dstFp32Buf, srcGm, 0, 1, 2048, 0, 0);
  } else {
    // Load 32 KB (1024 blocks) into upper half of the 64 KB hBuf
    auto* dst16 = reinterpret_cast<__ubuf__ StateT*>(dstFp32Buf) + kSsmElems;
    copy_gm_to_ubuf(dst16, srcGm, 0, 1, 1024, 0, 0);
  }
}

template <typename StateT>
__aicore__ inline void UnpackState16KInPlace(__ubuf__ float* hBuf, __ubuf__ float* accBuf) {
  if constexpr (!IsSameType<StateT, float>::value) {
    // Upper half [32KB..64KB) holds 16384 StateT; accBuf (16 KB) is 100% free before MatVec128.
    auto* src16  = reinterpret_cast<__ubuf__ StateT*>(hBuf) + kSsmElems;
    auto* accU16 = reinterpret_cast<__ubuf__ uint16_t*>(accBuf);
    auto* hiU16  = reinterpret_cast<__ubuf__ uint16_t*>(src16 + 8192);
    // 1) Copy upper 8192 StateT (16 KB) into accBuf (64 repeats x 128 u16 = 8192 u16)
    vor(accU16, hiU16, hiU16, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // 2) Convert lower 8192 StateT -> hBuf[0..8192) (100% disjoint!)
    // 3) Convert upper 8192 StateT from accBuf -> hBuf[8192..16384) (100% disjoint!)
    if constexpr (IsSameType<StateT, bfloat16_t>::value) {
      vconv_bf162f32(hBuf,        src16,                                     128, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(hBuf + 8192, reinterpret_cast<__ubuf__ bfloat16_t*>(accBuf), 128, 1, 1, 8, 4);
    } else {
      vconv_f162f32(hBuf,        src16,                                     128, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vconv_f162f32(hBuf + 8192, reinterpret_cast<__ubuf__ half*>(accBuf),  128, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);
  }
}

template <typename StateT>
__aicore__ inline void CastFp32ToState16K(__ubuf__ StateT* dst16, __ubuf__ float* srcFp32) {
  if constexpr (IsSameType<StateT, bfloat16_t>::value) {
    vconv_f322bf16r(dst16,        srcFp32,        128, 1, 1, 4, 8);
    vconv_f322bf16r(dst16 + 8192, srcFp32 + 8192, 128, 1, 1, 4, 8);
  } else {
    vconv_f322f16r(dst16,        srcFp32,        128, 1, 1, 4, 8);
    vconv_f322f16r(dst16 + 8192, srcFp32 + 8192, 128, 1, 1, 4, 8);
  }
}

template <bool Fla, typename StateT = float>
__aicore__ inline void RunOneTokenStep(
    __ubuf__ float* hSrc,
    __ubuf__ float* hDst,
    __ubuf__ float* deltaBuf,
    event_t srcEv,
    event_t dstEv,
    bool waitLoadSrc,
    bool waitStoreDst,
    bool prefetchNextOnLast,
    __gm__ StateT* nextHInitGm,
    bool signalStoreToMte2,
    bool signalStoreToV,
    bool signalLastToMte2,
    __ubuf__ float* qRow,
    __ubuf__ float* kRow,
    __ubuf__ bfloat16_t* vBf16Row,
    float decayVal,
    float betaVal,
    __ubuf__ bfloat16_t* roBf16Row,
    __gm__ StateT* ssmCheckpointDstGm,
    bool waitStoreSrcOnFirst = false,
    bool waitStoreDstLowPrec = false,
    bool keepLowPrecStoreAsync = true) {
  auto* accBuf  = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  auto* predBuf = reinterpret_cast<__ubuf__ float*>(kUbPred);
  auto* brcVec  = reinterpret_cast<__ubuf__ float*>(kUbBrcVec);

  if (waitLoadSrc) {
    wait_flag(PIPE_MTE2, PIPE_V, srcEv);
    if constexpr (!IsSameType<StateT, float>::value) {
      // Wait for previous head's last-token async 32KB MTE3 store from hSrc[0..32KB)
      // before unpacking in16 from hSrc[32KB..64KB) -> hSrc[0..64KB).
      if (waitStoreSrcOnFirst) {
        wait_flag(PIPE_MTE3, PIPE_V, srcEv);
      }
      UnpackState16KInPlace<StateT>(hSrc, accBuf);
    }
  }

  // Step 1: pred_raw = hSrc^T * k_t (hSrc is read-only; hDst MTE3 store keeps draining!)
  if constexpr (Fla) {
    Broadcast128(brcVec, kRow);
  }
  vconv_bf162f32(deltaBuf, vBf16Row, 2, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  MatVec128<Fla>(predBuf, hSrc, kRow, brcVec, accBuf);

  // Step 2: delta = (v_t - decay * pred_raw) * beta (fused vaxpy with -decayVal!)
  float negDecay = -decayVal;
  vaxpy(deltaBuf, predBuf, negDecay, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(deltaBuf, deltaBuf, betaVal, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  // Step 3: Deferred MTE3 wait right before first write to hDst (maximizes MTE3 overlap!)
  if constexpr (IsSameType<StateT, float>::value) {
    if (waitStoreDst) {
      wait_flag(PIPE_MTE3, PIPE_V, dstEv);
    }
  } else {
    if (waitStoreDstLowPrec) {
      wait_flag(PIPE_MTE3, PIPE_V, dstEv);
    }
  }

  // Step 4: hDst = k_t * delta^T (2R/1W vmul) + decay * hSrc (2R/1W vaxpy, 0 bank conflict!)
  if constexpr (Fla) {
    vmul(hDst,      deltaBuf,      brcVec, 128, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, deltaBuf + 64, brcVec, 128, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    // Overlap Broadcast128(brcVec, qRow) right alongside vaxpy (disjoint operands)!
    Broadcast128(brcVec, qRow);
    pipe_barrier(PIPE_V);
  } else {
    Broadcast128(brcVec, deltaBuf);
    pipe_barrier(PIPE_V);
    vmul(hDst,      kRow,      brcVec, 128, 1, 1, 0, 16, 0, 1);
    vmul(hDst + 64, kRow + 64, brcVec, 128, 1, 1, 0, 16, 0, 1);
    pipe_barrier(PIPE_V);
    vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
    vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }

  if constexpr (IsSameType<StateT, float>::value) {
    // On last token: hSrc is now dead for PIPE_V -> prefetch next head H_init into hSrc!
    if (prefetchNextOnLast) {
      set_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_MTE3, PIPE_MTE2, srcEv);
      LoadState16K<StateT>(hSrc, nextHInitGm);
      set_flag(PIPE_MTE2, PIPE_V, srcEv);
    }

    // Step 5: Immediately stream hDst checkpoint to GM (overlaps with Q readout + next token's pred!)
    set_flag(PIPE_V, PIPE_MTE3, dstEv);
    wait_flag(PIPE_V, PIPE_MTE3, dstEv);
    copy_ubuf_to_gm(ssmCheckpointDstGm, hDst, 0, 1, 2048, 0, 0);
    if (signalStoreToMte2 || signalLastToMte2) {
      set_flag(PIPE_MTE3, PIPE_MTE2, dstEv);
    } else if (signalStoreToV) {
      set_flag(PIPE_MTE3, PIPE_V, dstEv);
    }

    // Step 6: Readout = hDst^T * q_t (brcVec already holds brcQ for Fla!)
    MatVec128<Fla>(predBuf, hDst, qRow, brcVec, accBuf);
    vconv_f322bf16r(roBf16Row, predBuf, 2, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
  } else {
    // Step 5 (low-prec ZERO-STALL async pipeline!):
    // hSrc (64 KB) is now DEAD for PIPE_V, while hDst (64 KB, bank-deconflicted!) holds FP32 H_t.
    // Pack hDst -> hSrc[0..32KB) (0 bank conflict!) and issue a single coalesced 32 KB async MTE3 store.
    // On last token with prefetchNextOnLast, MTE2 loads next head's 32 KB in16 into DISJOINT hSrc[32KB..64KB)
    // completely in parallel with MTE3 (hSrc[0..32KB)) AND Step 6 Readout (hDst)!
    auto* out16 = reinterpret_cast<__ubuf__ StateT*>(hSrc);
    CastFp32ToState16K<StateT>(out16, hDst);
    set_flag(PIPE_V, PIPE_MTE3, srcEv);
    wait_flag(PIPE_V, PIPE_MTE3, srcEv);
    copy_ubuf_to_gm(ssmCheckpointDstGm, out16, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, srcEv);

    if (prefetchNextOnLast) {
      set_flag(PIPE_V, PIPE_MTE2, srcEv);
      wait_flag(PIPE_V, PIPE_MTE2, srcEv);
      LoadState16K<StateT>(hSrc, nextHInitGm);
      set_flag(PIPE_MTE2, PIPE_V, srcEv);
    }

    // Step 6: Readout = hDst^T * q_t (overlaps 100% with MTE3 on hSrc[0..32KB) and MTE2 on hSrc[32KB..64KB)!)
    MatVec128<Fla>(predBuf, hDst, qRow, brcVec, accBuf);
    vconv_f322bf16r(roBf16Row, predBuf, 2, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    if (!keepLowPrecStoreAsync) {
      wait_flag(PIPE_MTE3, PIPE_V, srcEv);
    }
  }
}

template <bool Fla, int32_t StaticS, typename StateT = float>
__aicore__ inline int32_t RunHeadRecurrent(
    int32_t S,
    int32_t initBuf,
    bool prevHeadStoredOtherBuf,
    bool hasNextHead,
    bool nextIsNewGroup,
    __gm__ StateT* nextHInitGm,
    __ubuf__ float* qBaseFp32,
    __ubuf__ float* kBaseFp32,
    __ubuf__ bfloat16_t* vBaseBf16,
    const float* headDecay,
    const float* headBeta,
    __gm__ StateT* ssmWriteBaseGm,
    int64_t ssmCpStepElems) {
  auto* h0      = reinterpret_cast<__ubuf__ float*>(kUbH0);
  auto* h1      = reinterpret_cast<__ubuf__ float*>(kUbH1);
  auto* deltaH0 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH0);
  auto* deltaH1 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH1);
  auto* roCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbRoCache);

  if constexpr (StaticS == 4) {
    if (initBuf == 0) {
      RunOneTokenStep<Fla, StateT>(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
          true, prevHeadStoredOtherBuf, false, nullptr,
          false, true, false,
          qBaseFp32 + 0 * 128, kBaseFp32 + 0 * 128, vBaseBf16 + 0 * 128,
          headDecay[0], headBeta[0], roCache + 0 * 128,
          ssmWriteBaseGm + 0 * ssmCpStepElems,
          prevHeadStoredOtherBuf, false, true);
      RunOneTokenStep<Fla, StateT>(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
          false, false, false, nullptr,
          false, true, false,
          qBaseFp32 + 1 * 128, kBaseFp32 + 1 * 128, vBaseBf16 + 1 * 128,
          headDecay[1], headBeta[1], roCache + 1 * 128,
          ssmWriteBaseGm + 1 * ssmCpStepElems,
          false, true, true);
      RunOneTokenStep<Fla, StateT>(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
          false, true, false, nullptr,
          hasNextHead || nextIsNewGroup, false, false,
          qBaseFp32 + 2 * 128, kBaseFp32 + 2 * 128, vBaseBf16 + 2 * 128,
          headDecay[2], headBeta[2], roCache + 2 * 128,
          ssmWriteBaseGm + 2 * ssmCpStepElems,
          false, true, true);
      RunOneTokenStep<Fla, StateT>(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
          false, true, hasNextHead, nextHInitGm,
          false, hasNextHead, nextIsNewGroup,
          qBaseFp32 + 3 * 128, kBaseFp32 + 3 * 128, vBaseBf16 + 3 * 128,
          headDecay[3], headBeta[3], roCache + 3 * 128,
          ssmWriteBaseGm + 3 * ssmCpStepElems,
          false, true, hasNextHead);
      return 1;
    } else {
      RunOneTokenStep<Fla, StateT>(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
          true, prevHeadStoredOtherBuf, false, nullptr,
          false, true, false,
          qBaseFp32 + 0 * 128, kBaseFp32 + 0 * 128, vBaseBf16 + 0 * 128,
          headDecay[0], headBeta[0], roCache + 0 * 128,
          ssmWriteBaseGm + 0 * ssmCpStepElems,
          prevHeadStoredOtherBuf, false, true);
      RunOneTokenStep<Fla, StateT>(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
          false, false, false, nullptr,
          false, true, false,
          qBaseFp32 + 1 * 128, kBaseFp32 + 1 * 128, vBaseBf16 + 1 * 128,
          headDecay[1], headBeta[1], roCache + 1 * 128,
          ssmWriteBaseGm + 1 * ssmCpStepElems,
          false, true, true);
      RunOneTokenStep<Fla, StateT>(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
          false, true, false, nullptr,
          hasNextHead || nextIsNewGroup, false, false,
          qBaseFp32 + 2 * 128, kBaseFp32 + 2 * 128, vBaseBf16 + 2 * 128,
          headDecay[2], headBeta[2], roCache + 2 * 128,
          ssmWriteBaseGm + 2 * ssmCpStepElems,
          false, true, true);
      RunOneTokenStep<Fla, StateT>(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
          false, true, hasNextHead, nextHInitGm,
          false, hasNextHead, nextIsNewGroup,
          qBaseFp32 + 3 * 128, kBaseFp32 + 3 * 128, vBaseBf16 + 3 * 128,
          headDecay[3], headBeta[3], roCache + 3 * 128,
          ssmWriteBaseGm + 3 * ssmCpStepElems,
          false, true, hasNextHead);
      return 0;
    }
  } else {
    for (int32_t t = 0; t < S; ++t) {
      const int32_t srcBuf = initBuf ^ (t & 1);
      const bool waitLoad = (t == 0);
      const bool waitStore = (t == 0) ? prevHeadStoredOtherBuf : (t >= 2);
      const bool isLast = (t == S - 1);
      const bool isSecLast = (t == S - 2);
      const bool prefNext = isLast && hasNextHead;
      const bool sigMte2 = isSecLast && (hasNextHead || nextIsNewGroup);
      const bool sigLastMte2 = isLast && nextIsNewGroup;
      const bool sigV = (!isLast && !isSecLast) || (isLast && hasNextHead);
      const bool waitSrcFirstLP = (t == 0) && prevHeadStoredOtherBuf;
      const bool waitDstLP = (t >= 1);
      const bool keepAsyncLP = (!isLast) || hasNextHead;

      if (srcBuf == 0) {
        RunOneTokenStep<Fla, StateT>(h0, h1, deltaH1, EVENT_ID0, EVENT_ID1,
            waitLoad, waitStore, prefNext, nextHInitGm,
            sigMte2, sigV, sigLastMte2,
            qBaseFp32 + t * 128, kBaseFp32 + t * 128, vBaseBf16 + t * 128,
            headDecay[t], headBeta[t], roCache + t * 128,
            ssmWriteBaseGm + static_cast<int64_t>(t) * ssmCpStepElems,
            waitSrcFirstLP, waitDstLP, keepAsyncLP);
      } else {
        RunOneTokenStep<Fla, StateT>(h1, h0, deltaH0, EVENT_ID1, EVENT_ID0,
            waitLoad, waitStore, prefNext, nextHInitGm,
            sigMte2, sigV, sigLastMte2,
            qBaseFp32 + t * 128, kBaseFp32 + t * 128, vBaseBf16 + t * 128,
            headDecay[t], headBeta[t], roCache + t * 128,
            ssmWriteBaseGm + static_cast<int64_t>(t) * ssmCpStepElems,
            waitSrcFirstLP, waitDstLP, keepAsyncLP);
      }
    }
    return initBuf ^ ((S - 1) & 1);
  }
}

// ============================================================================
// TEMPLATE FAMILY 1: FUSED_QK_GRP v3 (KERNEL_TYPE_AIV_ONLY, 0:1, ZERO SyncAll!)
//   - Single-Batch Coalesced Upfront Conv1d (for B=4, 12, 16 on 35B TP2: 1-shot 9 DMAs total!)
//   - Multi-Batch Upfront Conv1d (when all G groups fit in kUbQkRegion)
//   - Streaming path for large G / large S up to S=17
// ============================================================================
template <bool Fla, int32_t StaticS, typename StateT = float>
__aicore__ inline void RunFusedQkGroup(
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
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t runtimeS,
    int32_t NK,
    int32_t NV) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t S = (StaticS > 0) ? StaticS : runtimeS;
  const int32_t coreIdx = get_block_idx();
  const int32_t coreNum = get_block_num();
  const int32_t totalGroups = B * NK;
  const int32_t gStart = (coreIdx * totalGroups) / coreNum;
  const int32_t gEnd   = ((coreIdx + 1) * totalGroups) / coreNum;
  if (gStart >= gEnd) {
    return;
  }

  const int32_t numGroups = gEnd - gStart;
  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t rowElems = tilesPerGrp * kHeadDim;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convStateLen = S + 2;
  const int32_t convStateStride = convStateLen * convDim;
  const int32_t vWidth = NV * kHeadDim;
  const int64_t ssmCpStride = static_cast<int64_t>(NV) * kSsmElems;

  const uint16_t convStrideBlk  = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t convVStrideBlk = static_cast<uint16_t>((convDim - ratio * kHeadDim) / 16);
  const uint16_t ubStrideQ      = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t ubStrideV      = static_cast<uint16_t>(2 * 8);
  const uint16_t zOutStrideBlk  = static_cast<uint16_t>((NV - 1) * 8);

  InitStaticParams(normWGm, aLogGm, dtBiasGm, NV);

  const int32_t maxChunkAcc = 16384 / (2 * tilesPerGrp * 512);
  const int32_t chunkS = (S < maxChunkAcc) ? S : maxChunkAcc;

  const int32_t totalHeadsCore = numGroups * ratio;
  const int32_t upfrontQkBytes = numGroups * (S * 1024 + ratio * S * 256);
  const bool canUpfrontAll = (upfrontQkBytes <= kUbQkRegionSize) &&
                             (numGroups * S <= 32) &&
                             (totalHeadsCore <= 16) &&
                             (totalHeadsCore * S <= 64);

  if (canUpfrontAll) {
    auto* qAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kAllFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + numGroups * S * 512);
    auto* vAllBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + numGroups * S * 1024);

    int32_t vBi[16], vHv[16], vGrpIdx[16], vLv[16];
    int64_t vReadCp[16], vWriteCp[16];
    int32_t validCount = 0;

    // Check SINGLE-BATCH COALESCED UPFRONT CONV1D (100% of cores at B=4, 12, 16 on 35B TP2!):
    //   All numGroups belong to same batch bIdx, total tiles T = numGroups * (2 + ratio) <= 12,
    //   and S <= 5 so 4*T*512 <= 24576 B and (S+3)*T*256 <= 24576 B!
    const int32_t b0 = gStart / NK;
    const int32_t bLast = (gEnd - 1) / NK;
    const int32_t totTiles = numGroups * tilesPerGrp;
    const bool singleBatchCoalesced = (b0 == bLast) && (numGroups >= 2) &&
                                      (totTiles <= 12) && (S <= 5);

    if (singleBatchCoalesced) {
      const int32_t hk0 = gStart % NK;
      const int32_t hv0 = hk0 * ratio;
      const int32_t readSlot = readIdxGm[b0];
      const int32_t writeSlot = writeIdxGm[b0];
      const int32_t accepted = acceptedGm[b0];

      if (readSlot < 0 || writeSlot < 0) {
        auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                   static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        for (int32_t h = 0; h < totalHeadsCore; ++h) {
          copy_ubuf_to_gm(outGm + static_cast<int64_t>(b0) * S * vWidth + (hv0 + h) * kHeadDim,
                          outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
        }
        pipe_barrier(PIPE_ALL);
        return;
      }

      const int64_t rCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
      const int64_t wCp = static_cast<int64_t>(writeSlot) * S;
      for (int32_t gi = 0; gi < numGroups; ++gi) {
        for (int32_t lv = 0; lv < ratio; ++lv) {
          vBi[validCount] = b0;
          vHv[validCount] = hv0 + gi * ratio + lv;
          vGrpIdx[validCount] = gi;
          vLv[validCount] = lv;
          vReadCp[validCount] = rCp;
          vWriteCp[validCount] = wCp;
          ++validCount;
        }
      }

      // Immediately prefetch Head 0 H_init into hBuf0 while 1-shot coalesced Conv1d runs in hBuf1!
      LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                           ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      // Coalesced UB layout inside hBuf1 (64 KB) + accBuf (16 KB) + brcVec (4 KB):
      //   hBuf1[0 .. 24,576)      : convWFp32  (4 * T * 512 <= 24,576 B)
      //   hBuf1[24,576 .. 49,152) : convInBf16 ((S+3) * T * 256 <= 24,576 B)
      //   accBuf[0 .. 12,288)     : convWBf16 (initially), then convAcc(6144) + convTmp(6144) per token!
      //   brcVec[0 .. 3,072)      : convOutBf16 (T * 256 <= 3,072 B) per token!
      // Row layout of T = G * (2 + R) tiles: [Q_0..Q_{G-1} | K_0..K_{G-1} | V_0..V_{G*R-1}]!
      const int32_t qTiles = numGroups;
      const int32_t vTiles = numGroups * ratio;
      const int32_t cRowElems = totTiles * kHeadDim;
      const uint16_t lenQBlk = static_cast<uint16_t>(qTiles * 8);
      const uint16_t lenVBlk = static_cast<uint16_t>(vTiles * 8);
      const uint16_t gmGapQ  = static_cast<uint16_t>((convDim - qTiles * kHeadDim) / 16);
      const uint16_t gmGapV  = static_cast<uint16_t>((convDim - vTiles * kHeadDim) / 16);
      const uint16_t ubGapQ  = static_cast<uint16_t>((totTiles - qTiles) * 8);
      const uint16_t ubGapV  = static_cast<uint16_t>((totTiles - vTiles) * 8);

      auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH1);
      auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH1 + 24576);
      auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
      auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 6144);
      auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);

      const int32_t qOff = hk0 * kHeadDim;
      const int32_t kOff = (NK + hk0) * kHeadDim;
      const int32_t vOff = (2 * NK + hv0) * kHeadDim;

      // ONLY 9 COALESCED 2D DMAs FOR ALL G GROUPS COMBINED!
      copy_gm_to_ubuf(convWBf16 + 0,                   convWGm + qOff, 0, 4, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convWBf16 + qTiles * kHeadDim,   convWGm + kOff, 0, 4, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convWBf16 + 2*qTiles * kHeadDim, convWGm + vOff, 0, 4, lenVBlk, gmGapV, ubGapV);

      __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                      static_cast<int64_t>(accepted - 1) * convDim;
      copy_gm_to_ubuf(convInBf16 + 0,                   csReadBase + qOff, 0, 3, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convInBf16 + qTiles * kHeadDim,   csReadBase + kOff, 0, 3, lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(convInBf16 + 2*qTiles * kHeadDim, csReadBase + vOff, 0, 3, lenVBlk, gmGapV, ubGapV);

      __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(b0) * S * convDim;
      __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * cRowElems;
      copy_gm_to_ubuf(qkvDst + 0,                   qkvBase + qOff, 0, static_cast<uint16_t>(S), lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(qkvDst + qTiles * kHeadDim,   qkvBase + kOff, 0, static_cast<uint16_t>(S), lenQBlk, gmGapQ, ubGapQ);
      copy_gm_to_ubuf(qkvDst + 2*qTiles * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(S), lenVBlk, gmGapV, ubGapV);

      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

      // ONLY 3 COALESCED 2D STORES FOR ALL G GROUPS' convStateOut!
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
      __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(writeSlot) * convStateStride;
      __ubuf__ bfloat16_t* csSrc = convInBf16 + cRowElems;
      copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,                   0, static_cast<uint16_t>(convStateLen), lenQBlk, ubGapQ, gmGapQ);
      copy_ubuf_to_gm(csWriteBase + kOff, csSrc + qTiles * kHeadDim,   0, static_cast<uint16_t>(convStateLen), lenQBlk, ubGapQ, gmGapQ);
      copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2*qTiles * kHeadDim, 0, static_cast<uint16_t>(convStateLen), lenVBlk, ubGapV, gmGapV);

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      const uint8_t wRep = static_cast<uint8_t>(4 * totTiles * 2);
      const uint8_t tRep = static_cast<uint8_t>(totTiles * 2);
      vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      // Process 1 token at a time across ALL totTiles (=12) tiles in parallel!
      for (int32_t ct = 0; ct < S; ++ct) {
        vconv_bf162f32(convTmp, convInBf16 + (ct + 0) * cRowElems, tRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmul(convAcc, convWFp32 + 0 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vconv_bf162f32(convTmp, convInBf16 + (ct + 1) * cRowElems, tRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(convAcc, convWFp32 + 1 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vconv_bf162f32(convTmp, convInBf16 + (ct + 2) * cRowElems, tRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(convAcc, convWFp32 + 2 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vconv_bf162f32(convTmp, convInBf16 + (ct + 3) * cRowElems, tRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(convAcc, convWFp32 + 3 * cRowElems, convTmp, tRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // SiLU over all totTiles tiles of token ct
        vmuls(convTmp, convAcc, -1.0f, tRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(convTmp, convTmp, tRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(convTmp, convTmp, 1.0f, tRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(convAcc, convAcc, convTmp, tRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        if (ct > 0) {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
        vconv_f322bf16r(convOutBf16, convAcc, tRep, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        __gm__ bfloat16_t* coTok = convOutGm + static_cast<int64_t>(b0 * S + ct) * convDim;
        copy_ubuf_to_gm(coTok + qOff, convOutBf16 + 0,                   0, 1, lenQBlk, 0, 0);
        copy_ubuf_to_gm(coTok + kOff, convOutBf16 + qTiles * kHeadDim,   0, 1, lenQBlk, 0, 0);
        copy_ubuf_to_gm(coTok + vOff, convOutBf16 + 2*qTiles * kHeadDim, 0, 1, lenVBlk, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

        // Extract Q, K (FP32) and V (BF16) into upfront caches (group-major [gi][ct])
        for (int32_t gi = 0; gi < numGroups; ++gi) {
          vconv_bf162f32(qAllFp32 + (gi * S + ct) * kHeadDim,
                         convOutBf16 + gi * kHeadDim, 2, 1, 1, 8, 4);
          vconv_bf162f32(kAllFp32 + (gi * S + ct) * kHeadDim,
                         convOutBf16 + (qTiles + gi) * kHeadDim, 2, 1, 1, 8, 4);
          for (int32_t lv = 0; lv < ratio; ++lv) {
            auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vAllBf16 + ((gi * ratio + lv) * S + ct) * kHeadDim);
            auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(convOutBf16 + (2 * qTiles + gi * ratio + lv) * kHeadDim);
            vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
          }
        }
        pipe_barrier(PIPE_V);
      }
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    } else {
      // Multi-batch or single-group upfront Conv1d
      bool firstHPrefetched = false;
      bool zeroOutPending = false;
      bool prevConvPending = false;
      for (int32_t gi = 0; gi < numGroups; ++gi) {
        const int32_t g = gStart + gi;
        const int32_t bIdx = g / NK;
        const int32_t hk = g % NK;
        const int32_t hv0 = hk * ratio;
        const int32_t readSlot = readIdxGm[bIdx];
        const int32_t writeSlot = writeIdxGm[bIdx];
        const int32_t accepted = acceptedGm[bIdx];

        if (readSlot < 0 || writeSlot < 0) {
          auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
          if (!zeroOutPending) {
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                       static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            zeroOutPending = true;
          }
          for (int32_t lv = 0; lv < ratio; ++lv) {
            copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + (hv0 + lv) * kHeadDim,
                            outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
          }
          continue;
        }

        const int64_t rCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
        const int64_t wCp = static_cast<int64_t>(writeSlot) * S;
        for (int32_t lv = 0; lv < ratio; ++lv) {
          vBi[validCount]      = bIdx;
          vHv[validCount]      = hv0 + lv;
          vGrpIdx[validCount]  = gi;
          vLv[validCount]      = lv;
          vReadCp[validCount]  = rCp;
          vWriteCp[validCount] = wCp;
          ++validCount;
        }

        if (!firstHPrefetched) {
          LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                               ssmStateGm + rCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          firstHPrefetched = true;
        }

        auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH1);
        auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
        auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH1 + 12288);
        auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1 + 43008);
        auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
        auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);
        auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);

        const int32_t qOff = hk * kHeadDim;
        const int32_t kOff = (NK + hk) * kHeadDim;
        const int32_t vOff = (2 * NK + hv0) * kHeadDim;

        if (prevConvPending) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
          prevConvPending = false;
        }

        copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

        __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                        static_cast<int64_t>(accepted - 1) * convDim;
        copy_gm_to_ubuf(convInBf16 + 0,            csReadBase + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convInBf16 + kHeadDim,     csReadBase + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csReadBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

        __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(bIdx) * S * convDim;
        __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * rowElems;
        copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
        copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(S), static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(writeSlot) * convStateStride;
        __ubuf__ bfloat16_t* csSrc = convInBf16 + rowElems;
        copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,            0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
        copy_ubuf_to_gm(csWriteBase + kOff, csSrc + kHeadDim,     0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
        copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2 * kHeadDim, 0, static_cast<uint16_t>(convStateLen), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
        vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        const uint8_t rowRep = static_cast<uint8_t>(tilesPerGrp * 2);
        for (int32_t t0 = 0; t0 < S; t0 += chunkS) {
          const int32_t cs = (S - t0 < chunkS) ? (S - t0) : chunkS;
          const uint8_t inRep  = static_cast<uint8_t>((cs + 3) * tilesPerGrp * 2);
          const uint8_t outRep = static_cast<uint8_t>(cs * tilesPerGrp * 2);

          vconv_bf162f32(convInFp32, convInBf16 + t0 * rowElems, inRep, 1, 1, 8, 4);
          pipe_barrier(PIPE_V);

          for (int32_t ct = 0; ct < cs; ++ct) {
            __ubuf__ float* aRow = convAcc + ct * rowElems;
            __ubuf__ float* in0  = convInFp32 + ct * rowElems;
            vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
          }

          vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);

          if (t0 > 0) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
          }
          vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8);
          pipe_barrier(PIPE_V);

          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
          __gm__ bfloat16_t* coBase = convOutGm + static_cast<int64_t>(bIdx * S + t0) * convDim;
          copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,            0, static_cast<uint16_t>(cs), 8, ubStrideQ, convStrideBlk);
          copy_ubuf_to_gm(coBase + kOff, convOutBf16 + kHeadDim,     0, static_cast<uint16_t>(cs), 8, ubStrideQ, convStrideBlk);
          copy_ubuf_to_gm(coBase + vOff, convOutBf16 + 2 * kHeadDim, 0, static_cast<uint16_t>(cs), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);
          pipe_barrier(PIPE_MTE3);
          set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

          for (int32_t ct = 0; ct < cs; ++ct) {
            __ubuf__ bfloat16_t* srcRow = convOutBf16 + ct * rowElems;
            vconv_bf162f32(qAllFp32 + (gi * S + t0 + ct) * kHeadDim, srcRow + 0,        2, 1, 1, 8, 4);
            vconv_bf162f32(kAllFp32 + (gi * S + t0 + ct) * kHeadDim, srcRow + kHeadDim, 2, 1, 1, 8, 4);
            for (int32_t lv = 0; lv < ratio; ++lv) {
              auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vAllBf16 + ((gi * ratio + lv) * S + t0 + ct) * kHeadDim);
              auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcRow + (2 + lv) * kHeadDim);
              vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
            }
          }
          pipe_barrier(PIPE_V);
        }

        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        if (gi + 1 < numGroups) {
          pipe_barrier(PIPE_MTE3);
          set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
          prevConvPending = true;
        }
      }
      if (prevConvPending) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
      }
      if (zeroOutPending) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      }
      if (validCount == 0) {
        pipe_barrier(PIPE_ALL);
        return;
      }
    }

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    NormalizeQkRows<true>(numGroups * S, qAllFp32, accBuf,
                          reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                          reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
    NormalizeQkRows<false>(numGroups * S, kAllFp32, accBuf,
                           reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                           reinterpret_cast<__ubuf__ float*>(kUbBrcRms));

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    float decayReg[64];
    float betaReg[64];
    PrecomputeGatesViaMte2(validCount, S, NV, vBi, vHv, aGm, bGm, decayReg, betaReg);

    int32_t initBuf = 0;
    bool outStorePending = false;
    bool zWaitFree = false;
    auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);

    for (int32_t k = 0; k < validCount; ++k) {
      const int32_t bIdx = vBi[k];
      const int32_t hv   = vHv[k];
      const int32_t gi   = vGrpIdx[k];
      const int32_t lv   = vLv[k];
      const bool hasNext = (k + 1 < validCount);

      if (zWaitFree) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        zWaitFree = false;
      }
      copy_gm_to_ubuf(zCache,
                      zGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

      __gm__ StateT* nextHInitGm = hasNext
          ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
          : nullptr;

      initBuf = RunHeadRecurrent<Fla, StaticS, StateT>(
          S, initBuf,
          (k > 0),
          hasNext,
          false,
          nextHInitGm,
          qAllFp32 + gi * S * kHeadDim,
          kAllFp32 + gi * S * kHeadDim,
          vAllBf16 + (gi * ratio + lv) * S * kHeadDim,
          decayReg + k * S,
          betaReg + k * S,
          ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
      }
      BatchedRmsNormSiluMtp(S);
      if (hasNext) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        zWaitFree = true;
      }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    if (outStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    pipe_barrier(PIPE_ALL);
    return;
  }

  // ---- GENERAL STREAMING PATH (large G or large S up to S=17) ----
  const bool keepAllVInUb = (S * 1024 + ratio * S * 256 <= kUbQkRegionSize);
  auto* qCacheFp32  = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
  auto* kCacheFp32  = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + (keepAllVInUb ? S * 512 : 8704));
  auto* vRegionBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(
      kUbQkRegion + (keepAllVInUb ? S * 1024 : 17408));

  bool outStorePending = false;
  int32_t curInitBuf = 0;
  bool hBufHasPendingMte3[2] = {false, false};

  for (int32_t g = gStart; g < gEnd; ++g) {
    const int32_t bIdx = g / NK;
    const int32_t hk = g % NK;
    const int32_t hv0 = hk * ratio;
    const int32_t readSlot = readIdxGm[bIdx];
    const int32_t writeSlot = writeIdxGm[bIdx];
    const int32_t accepted = acceptedGm[bIdx];

    if (readSlot < 0 || writeSlot < 0) {
      auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
      }
      vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                 static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      for (int32_t lv = 0; lv < ratio; ++lv) {
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + (hv0 + lv) * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      }
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
      continue;
    }

    const int32_t convBuf = curInitBuf ^ 1;
    const int32_t convBufAddr = (convBuf == 0) ? kUbH0 : kUbH1;
    const int32_t initBufAddr = (curInitBuf == 0) ? kUbH0 : kUbH1;

    const int64_t readCp = static_cast<int64_t>(readSlot) * S + (accepted - 1);
    const int64_t writeCpBase = static_cast<int64_t>(writeSlot) * S;
    if (hBufHasPendingMte3[curInitBuf]) {
      if (curInitBuf == 0) {
        if constexpr (IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      } else {
        if constexpr (IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
      hBufHasPendingMte3[curInitBuf] = false;
    }
    LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(initBufAddr),
                         ssmStateGm + readCp * ssmCpStride + static_cast<int64_t>(hv0) * kSsmElems);
    if (curInitBuf == 0) {
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    if (hBufHasPendingMte3[convBuf]) {
      if (convBuf == 0) {
        if constexpr (IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      } else {
        if constexpr (IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
      hBufHasPendingMte3[convBuf] = false;
    }

    auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(convBufAddr);
    auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
    auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(convBufAddr + 12288);
    auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(convBufAddr + 43008);
    auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);
    auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);

    const int32_t qOff = hk * kHeadDim;
    const int32_t kOff = (NK + hk) * kHeadDim;
    const int32_t vOff = (2 * NK + hv0) * kHeadDim;

    copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(readSlot) * convStateStride +
                                    static_cast<int64_t>(accepted - 1) * convDim;
    copy_gm_to_ubuf(convInBf16 + 0,            csReadBase + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convInBf16 + kHeadDim,     csReadBase + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csReadBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(bIdx) * S * convDim;
    __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * rowElems;
    copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, static_cast<uint16_t>(S), 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(S), static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(writeSlot) * convStateStride;
    __ubuf__ bfloat16_t* csSrc = convInBf16 + rowElems;
    copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,            0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
    copy_ubuf_to_gm(csWriteBase + kOff, csSrc + kHeadDim,     0, static_cast<uint16_t>(convStateLen), 8, ubStrideQ, convStrideBlk);
    copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2 * kHeadDim, 0, static_cast<uint16_t>(convStateLen), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
    vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    const uint8_t rowRep = static_cast<uint8_t>(tilesPerGrp * 2);
    for (int32_t t0 = 0; t0 < S; t0 += chunkS) {
      const int32_t cs = (S - t0 < chunkS) ? (S - t0) : chunkS;
      const uint8_t inRep  = static_cast<uint8_t>((cs + 3) * tilesPerGrp * 2);
      const uint8_t outRep = static_cast<uint8_t>(cs * tilesPerGrp * 2);

      vconv_bf162f32(convInFp32, convInBf16 + t0 * rowElems, inRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      for (int32_t ct = 0; ct < cs; ++ct) {
        __ubuf__ float* aRow = convAcc + ct * rowElems;
        __ubuf__ float* in0  = convInFp32 + ct * rowElems;
        vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }

      vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);

      if (t0 > 0) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
      }
      vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8);
      pipe_barrier(PIPE_V);

      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
      __gm__ bfloat16_t* coBase = convOutGm + static_cast<int64_t>(bIdx * S + t0) * convDim;
      copy_ubuf_to_gm(coBase + qOff, convOutBf16 + 0,            0, static_cast<uint16_t>(cs), 8, ubStrideQ, convStrideBlk);
      copy_ubuf_to_gm(coBase + kOff, convOutBf16 + kHeadDim,     0, static_cast<uint16_t>(cs), 8, ubStrideQ, convStrideBlk);
      copy_ubuf_to_gm(coBase + vOff, convOutBf16 + 2 * kHeadDim, 0, static_cast<uint16_t>(cs), static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);
      pipe_barrier(PIPE_MTE3);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

      for (int32_t ct = 0; ct < cs; ++ct) {
        __ubuf__ bfloat16_t* srcRow = convOutBf16 + ct * rowElems;
        vconv_bf162f32(qCacheFp32 + (t0 + ct) * kHeadDim, srcRow + 0,        2, 1, 1, 8, 4);
        vconv_bf162f32(kCacheFp32 + (t0 + ct) * kHeadDim, srcRow + kHeadDim, 2, 1, 1, 8, 4);
        if (keepAllVInUb) {
          for (int32_t lv = 0; lv < ratio; ++lv) {
            auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vRegionBf16 + (lv * S + t0 + ct) * kHeadDim);
            auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcRow + (2 + lv) * kHeadDim);
            vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
          }
        }
      }
      pipe_barrier(PIPE_V);
    }

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    if (!keepAllVInUb) {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    }

    NormalizeQkRows<true>(S,  qCacheFp32, convAcc,
                          reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                          reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
    NormalizeQkRows<false>(S, kCacheFp32, convAcc,
                           reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                           reinterpret_cast<__ubuf__ float*>(kUbBrcRms));

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    int32_t gBi[4], gHv[4];
    for (int32_t lv = 0; lv < ratio; ++lv) {
      gBi[lv] = bIdx;
      gHv[lv] = hv0 + lv;
    }
    float grpDecay[4 * kMaxS];
    float grpBeta[4 * kMaxS];
    PrecomputeGatesViaMte2(ratio, S, NV, gBi, gHv, aGm, bGm, grpDecay, grpBeta);

    int32_t headInitBuf = curInitBuf;
    const bool hasNextGrp = (g + 1 < gEnd);

    for (int32_t lv = 0; lv < ratio; ++lv) {
      const int32_t hv = hv0 + lv;
      const bool hasNextHead = (lv + 1 < ratio);
      const bool nextIsNewGrp = (!hasNextHead) && hasNextGrp;

      auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
      copy_gm_to_ubuf(zCache,
                      zGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
      __ubuf__ bfloat16_t* vHeadBf16 = keepAllVInUb ? (vRegionBf16 + lv * S * kHeadDim) : vRegionBf16;
      if (!keepAllVInUb) {
        copy_gm_to_ubuf(vHeadBf16,
                        convOutGm + static_cast<int64_t>(bIdx) * S * convDim + (2 * NK + hv) * kHeadDim,
                        0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }

      __gm__ StateT* nextHInitGm = hasNextHead
          ? (ssmStateGm + readCp * ssmCpStride + static_cast<int64_t>(hv + 1) * kSsmElems)
          : nullptr;

      const int32_t nextInitBuf = RunHeadRecurrent<Fla, StaticS, StateT>(
          S, headInitBuf,
          (lv > 0),
          hasNextHead,
          nextIsNewGrp,
          nextHInitGm,
          qCacheFp32, kCacheFp32, vHeadBf16,
          grpDecay + lv * S,
          grpBeta + lv * S,
          ssmStateOutGm + writeCpBase * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      if (keepAllVInUb) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      }
      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
      }
      BatchedRmsNormSiluMtp(S);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

      if (nextIsNewGrp) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        hBufHasPendingMte3[0] = true;
        hBufHasPendingMte3[1] = true;
        curInitBuf = nextInitBuf ^ 1;
      }
      headInitBuf = nextInitBuf;
    }
  }

  if (hBufHasPendingMte3[0]) {
    if constexpr (IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  }
  if (hBufHasPendingMte3[1]) {
    if constexpr (IsSameType<StateT, float>::value) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  }
  if (outStorePending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// TEMPLATE FAMILY 2: HEAD_BALANCED v4 (KERNEL_TYPE_MIX_AIV_1_0, 0:1, 1-shot SyncAll)
// Upgraded in v4:
//   - Ping-pong Phase 1 Conv (zero inter-chunk MTE3->MTE2 wait!)
//   - Static S=4 ping-pong Q/K/V/Z prefetching overlapping RunHeadRecurrent (zero Q/K/V/Z stall!)
// ============================================================================
template <bool Fla, int32_t StaticS, typename StateT = float>
__aicore__ inline void RunHeadBalanced(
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
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t runtimeS,
    int32_t NK,
    int32_t NV,
    int32_t stateIdxWidth) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t S = (StaticS > 0) ? StaticS : runtimeS;
  const int32_t coreIdx = get_block_idx();
  const int32_t coreNum = get_block_num();
  const int32_t ratio = NV / NK;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convTileCount = 2 * NK + NV;
  const int32_t convStateLen = S + 2;
  const int32_t convStateStride = convStateLen * convDim;
  const int32_t vWidth = NV * kHeadDim;
  const int64_t ssmCpStride = static_cast<int64_t>(NV) * kSsmElems;
  const int32_t ssmSlotScale = (stateIdxWidth == 2) ? 1 : S;

  const uint16_t convStrideBlk = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t zOutStrideBlk = static_cast<uint16_t>((NV - 1) * 8);

  // ---- PHASE 1: Ping-Pong Parallel Coalesced Conv1d ----
  {
    const int32_t totalConvTasks = B * convTileCount;
    const int32_t cStart = (coreIdx * totalConvTasks) / coreNum;
    const int32_t cEnd   = ((coreIdx + 1) * totalConvTasks) / coreNum;

    if constexpr (StaticS == 4) {
      // Two 32 KB ping-pong slots in hBuf0 (0 and 32768):
      //   Each slot (maxT=4, S=4): convW(4KB) + convIn(7KB) + convOut(4KB) = 15KB <= 32KB!
      // hBuf1: convWFp32(8KB) | convInFp32(14KB) | convAcc(8KB) | convTmp(8KB) = 38KB <= 64KB!
      auto* convWFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
      auto* convInFp32 = reinterpret_cast<__ubuf__ float*>(kUbH1 + 8192);
      auto* convAcc    = reinterpret_cast<__ubuf__ float*>(kUbH1 + 24576);
      auto* convTmp    = reinterpret_cast<__ubuf__ float*>(kUbH1 + 40960);

      int32_t idx = cStart;
      int32_t pp = 0;
      bool slotPending[2] = {false, false};
      while (idx < cEnd) {
        const int32_t bIdx = idx / convTileCount;
        const int32_t tile0 = idx % convTileCount;
        int32_t T = 1;
        while (T < 4 && (idx + T) < cEnd && ((idx + T) / convTileCount) == bIdx) {
          ++T;
        }
        const int32_t rSlot = readIdxGm[bIdx * stateIdxWidth];
        const int32_t wSlot = writeIdxGm[bIdx * stateIdxWidth];
        if (rSlot < 0 || wSlot < 0) {
          idx += T;
          continue;
        }
        const int32_t accepted = acceptedGm[bIdx];
        const int32_t chOff = tile0 * kHeadDim;
        const int32_t rowElems = T * kHeadDim;
        const uint16_t lenBlk = static_cast<uint16_t>(T * 8);
        const uint16_t gmGapBlk = static_cast<uint16_t>((convDim - T * kHeadDim) / 16);

        const int32_t slotBase = kUbH0 + pp * 32768;
        auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase);
        auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase + 4096);
        auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase + 16384);

        if (slotPending[pp]) {
          if (pp == 0) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
          } else {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
          }
          slotPending[pp] = false;
        }

        copy_gm_to_ubuf(convWBf16, convWGm + chOff, 0, 4, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16,
                        convStateGm + static_cast<int64_t>(rSlot) * convStateStride +
                            static_cast<int64_t>(accepted - 1) * convDim + chOff,
                        0, 3, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16 + 3 * rowElems,
                        qkvGm + static_cast<int64_t>(bIdx) * 4 * convDim + chOff,
                        0, 4, lenBlk, gmGapBlk, 0);
        pipe_barrier(PIPE_MTE2);
        if (pp == 0) {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
          set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        } else {
          set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
          set_flag(PIPE_MTE2, PIPE_V,    EVENT_ID1);
          wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        }

        copy_ubuf_to_gm(convStateOutGm + static_cast<int64_t>(wSlot) * convStateStride + chOff,
                        convInBf16 + rowElems, 0, 6, lenBlk, 0, gmGapBlk);

        if (pp == 0) {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        const uint8_t wRep   = static_cast<uint8_t>(4 * T * 2);
        const uint8_t inRep  = static_cast<uint8_t>(7 * T * 2);
        const uint8_t rowRep = static_cast<uint8_t>(T * 2);
        const uint8_t outRep = static_cast<uint8_t>(4 * T * 2);

        vconv_bf162f32(convWFp32,  convWBf16,  wRep,  1, 1, 8, 4);
        vconv_bf162f32(convInFp32, convInBf16, inRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        for (int32_t t = 0; t < 4; ++t) {
          __ubuf__ float* aRow = convAcc + t * rowElems;
          __ubuf__ float* in0  = convInFp32 + t * rowElems;
          vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
        }

        vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
        vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
        vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

        if (pp == 0) {
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        }
        copy_ubuf_to_gm(convOutGm + static_cast<int64_t>(bIdx) * 4 * convDim + chOff,
                        convOutBf16, 0, 4, lenBlk, 0, gmGapBlk);
        if (idx + T < cEnd) {
          // Ensure both convStateOut and convOut MTE3 stores finish reading UB
          // before the next iteration reloads/overwrites this ping-pong slot.
          pipe_barrier(PIPE_MTE3);
          if (pp == 0) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
          } else {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
          }
          slotPending[pp] = true;
        }
        pp ^= 1;
        idx += T;
      }
      if (slotPending[0]) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
      }
      if (slotPending[1]) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
      }
    } else {
      auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0);
      auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH0 + 4096);
      auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 16384);
      auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
      auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbH1 + 32768);
      auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
      auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 49152);

      const int32_t maxT = (S <= 4) ? 4 : ((S <= 8) ? 2 : 1);
      int32_t idx = cStart;
      while (idx < cEnd) {
        const int32_t bIdx = idx / convTileCount;
        const int32_t tile0 = idx % convTileCount;
        int32_t T = 1;
        while (T < maxT && (idx + T) < cEnd && ((idx + T) / convTileCount) == bIdx) {
          ++T;
        }
        const int32_t rSlot = readIdxGm[bIdx * stateIdxWidth];
        const int32_t wSlot = writeIdxGm[bIdx * stateIdxWidth];
        if (rSlot < 0 || wSlot < 0) {
          idx += T;
          continue;
        }
        const int32_t accepted = acceptedGm[bIdx];
        const int32_t chOff = tile0 * kHeadDim;
        const int32_t rowElems = T * kHeadDim;
        const uint16_t lenBlk = static_cast<uint16_t>(T * 8);
        const uint16_t gmGapBlk = static_cast<uint16_t>((convDim - T * kHeadDim) / 16);

        copy_gm_to_ubuf(convWBf16, convWGm + chOff, 0, 4, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16,
                        convStateGm + static_cast<int64_t>(rSlot) * convStateStride +
                            static_cast<int64_t>(accepted - 1) * convDim + chOff,
                        0, 3, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16 + 3 * rowElems,
                        qkvGm + static_cast<int64_t>(bIdx) * S * convDim + chOff,
                        0, static_cast<uint16_t>(S), lenBlk, gmGapBlk, 0);
        pipe_barrier(PIPE_MTE2);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(convStateOutGm + static_cast<int64_t>(wSlot) * convStateStride + chOff,
                        convInBf16 + rowElems,
                        0, static_cast<uint16_t>(convStateLen), lenBlk, 0, gmGapBlk);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        const uint8_t wRep   = static_cast<uint8_t>(4 * T * 2);
        const uint8_t inRep  = static_cast<uint8_t>((S + 3) * T * 2);
        const uint8_t rowRep = static_cast<uint8_t>(T * 2);
        const uint8_t outRep = static_cast<uint8_t>(S * T * 2);

        vconv_bf162f32(convWFp32,  convWBf16,  wRep,  1, 1, 8, 4);
        vconv_bf162f32(convInFp32, convInBf16, inRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        for (int32_t t = 0; t < S; ++t) {
          __ubuf__ float* aRow = convAcc + t * rowElems;
          __ubuf__ float* in0  = convInFp32 + t * rowElems;
          vmul(aRow, convWFp32 + 0 * rowElems, in0 + 0 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
          vmla(aRow, convWFp32 + 1 * rowElems, in0 + 1 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
          vmla(aRow, convWFp32 + 2 * rowElems, in0 + 2 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
          vmla(aRow, convWFp32 + 3 * rowElems, in0 + 3 * rowElems, rowRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }

        vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
        vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
        vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(convOutGm + static_cast<int64_t>(bIdx) * S * convDim + chOff,
                        convOutBf16, 0, static_cast<uint16_t>(S), lenBlk, 0, gmGapBlk);
        // Ensure both convStateOut (convInBf16) and convOut (convOutBf16) MTE3
        // stores finish reading UB before the next iteration reloads/overwrites UB.
        pipe_barrier(PIPE_MTE3);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        idx += T;
      }
    }
  }

  // Initialize static params BEFORE SyncAll so normW/expALog/dtBias DMA overlaps with barrier tail!
  InitStaticParams(normWGm, aLogGm, dtBiasGm, NV);

  SyncAllAiv(14);

  const int32_t totalHeads = B * NV;
  const int32_t hStart = (coreIdx * totalHeads) / coreNum;
  const int32_t hEnd   = ((coreIdx + 1) * totalHeads) / coreNum;
  if (hStart >= hEnd) {
    return;
  }

  constexpr int32_t kMaxHeadsPerCore = 64;
  for (int32_t chunkStart = hStart; chunkStart < hEnd; chunkStart += kMaxHeadsPerCore) {
    const int32_t chunkEnd =
        (chunkStart + kMaxHeadsPerCore < hEnd) ? (chunkStart + kMaxHeadsPerCore) : hEnd;
    int32_t vBi[kMaxHeadsPerCore];
    int32_t vHv[kMaxHeadsPerCore];
    int32_t vHk[kMaxHeadsPerCore];
    int64_t vReadCp[kMaxHeadsPerCore];
    int64_t vWriteCp[kMaxHeadsPerCore];
    int32_t validCount = 0;

    bool zeroStorePending = false;
    for (int32_t hIdx = chunkStart; hIdx < chunkEnd; ++hIdx) {
      const int32_t bIdx = hIdx / NV;
      const int32_t hv = hIdx % NV;
      const int32_t rSsm = readIdxGm[bIdx * stateIdxWidth + stateIdxWidth - 1];
      const int32_t wSsm = writeIdxGm[bIdx * stateIdxWidth + stateIdxWidth - 1];
      if (rSsm < 0 || wSsm < 0) {
        auto* outCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache);
        if (!zeroStorePending) {
          vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(outCache),
                     static_cast<uint16_t>(0), static_cast<uint8_t>(S), 1, 1, 8, 8);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          zeroStorePending = true;
        }
        copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                        outCache, 0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
        continue;
      }
      const int32_t accepted = acceptedGm[bIdx];
      vBi[validCount] = bIdx;
      vHv[validCount] = hv;
      vHk[validCount] = hv / ratio;
      vReadCp[validCount]  = static_cast<int64_t>(rSsm) * ssmSlotScale + (accepted - 1);
      vWriteCp[validCount] = static_cast<int64_t>(wSsm) * ssmSlotScale;
      ++validCount;
    }
    if (zeroStorePending) {
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    if (validCount == 0) {
      pipe_barrier(PIPE_ALL);
      continue;
    }

  // Prefetch Head 0 H_init into hBuf0 immediately!
  LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                       ssmStateGm + vReadCp[0] * ssmCpStride + static_cast<int64_t>(vHv[0]) * kSsmElems);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  constexpr int32_t kGateBufCap = 256;
  const bool precompAll = (validCount * S <= kGateBufCap);
  float allDecay[kGateBufCap];
  float allBeta[kGateBufCap];
  if (precompAll) {
    PrecomputeGatesViaMte2(validCount, S, NV, vBi, vHv, aGm, bGm, allDecay, allBeta);
  }

  if constexpr (StaticS == 4) {
    // =========================================================================
    // STATIC S=4 ZERO-STALL PING-PONG Q/K/V/Z PREFETCH LOOP!
    // Layout in kUbQkRegion (23,680 B):
    //   qCacheFp32[2048] | kCacheFp32[2048] |
    //   vBuf0[1024] | vBuf1[1024] | qBf16_0[1024] | kBf16_0[1024] | qBf16_1[1024] | kBf16_1[1024]
    // Layout in kUbZCache (4,608 B):
    //   zBuf0[1024] | zBuf1[1024]
    // =========================================================================
    auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 2048);
    __ubuf__ bfloat16_t* vBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 4096),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 5120)};
    __ubuf__ bfloat16_t* qBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 6144),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 8192)};
    __ubuf__ bfloat16_t* kBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 7168),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 9216)};
    __ubuf__ bfloat16_t* zBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache + 1024)};
    auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);

    // Prefetch Head 0 Q, K, V, Z into slot 0 right now!
    {
      const int32_t b0 = vBi[0], hv0 = vHv[0], hk0 = vHk[0];
      const int64_t convOff0 = static_cast<int64_t>(b0) * 4 * convDim;
      copy_gm_to_ubuf(qBf16[0], convOutGm + convOff0 + hk0 * kHeadDim, 0, 4, 8, convStrideBlk, 0);
      copy_gm_to_ubuf(kBf16[0], convOutGm + convOff0 + (NK + hk0) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
      copy_gm_to_ubuf(vBuf[0],  convOutGm + convOff0 + (2 * NK + hv0) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
      copy_gm_to_ubuf(zBuf[0],  zGm + static_cast<int64_t>(b0) * 4 * vWidth + hv0 * kHeadDim, 0, 4, 8, zOutStrideBlk, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    int32_t initBuf = 0;
    int32_t cachedQkGrp = -1;
    bool outStorePending = false;

    for (int32_t k = 0; k < validCount; ++k) {
      const int32_t cur = k & 1;
      const int32_t nxt = cur ^ 1;
      const int32_t bIdx = vBi[k], hv = vHv[k], hk = vHk[k];
      const int32_t qkGrp = bIdx * NK + hk;
      const bool needQk = (qkGrp != cachedQkGrp);
      const bool hasNext = (k + 1 < validCount);

      // Wait for head k's Q/K/V/Z (for k>0 already finished during head k-1!)
      if (cur == 0) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
      }

      // Normalize Q/K if new QK group
      if (needQk) {
        vconv_bf162f32(qCacheFp32, qBf16[cur], 8, 1, 1, 8, 4);
        vconv_bf162f32(kCacheFp32, kBf16[cur], 8, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        NormalizeQkRows<true>(4,  qCacheFp32, accBuf,
                              reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                              reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
        NormalizeQkRows<false>(4, kCacheFp32, accBuf,
                               reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                               reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
        cachedQkGrp = qkGrp;
      }

      // IMMEDIATELY prefetch head k+1's Q/K/V/Z into slot nxt IN PARALLEL with head k's RunHeadRecurrent!
      if (hasNext) {
        if (k >= 1) {
          if (nxt == 0) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
          } else {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
          }
        }
        const int32_t nb = vBi[k + 1], nhv = vHv[k + 1], nhk = vHk[k + 1];
        const int32_t nGrp = nb * NK + nhk;
        const int64_t nConvOff = static_cast<int64_t>(nb) * 4 * convDim;
        if (nGrp != qkGrp) {
          copy_gm_to_ubuf(qBf16[nxt], convOutGm + nConvOff + nhk * kHeadDim, 0, 4, 8, convStrideBlk, 0);
          copy_gm_to_ubuf(kBf16[nxt], convOutGm + nConvOff + (NK + nhk) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
        }
        copy_gm_to_ubuf(vBuf[nxt], convOutGm + nConvOff + (2 * NK + nhv) * kHeadDim, 0, 4, 8, convStrideBlk, 0);
        copy_gm_to_ubuf(zBuf[nxt], zGm + static_cast<int64_t>(nb) * 4 * vWidth + nhv * kHeadDim, 0, 4, 8, zOutStrideBlk, 0);
        if (nxt == 0) {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        } else {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
      }

      __gm__ StateT* nextHInitGm = hasNext
          ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
          : nullptr;

      initBuf = RunHeadRecurrent<Fla, 4, StateT>(
          4, initBuf,
          (k > 0),
          hasNext,
          false,
          nextHInitGm,
          qCacheFp32, kCacheFp32, vBuf[cur],
          allDecay + k * 4,
          allBeta  + k * 4,
          ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
          ssmCpStride);

      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
      }
      BatchedRmsNormSiluMtp(4, zBuf[cur]);
      // Signal slot cur is now free for head k+2's MTE2 prefetch!
      if (k + 2 < validCount) {
        if (cur == 0) {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        } else {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        }
      }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * 4 * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, 4, 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    if (outStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    pipe_barrier(PIPE_ALL);
    continue;
  }

  // General dynamic-S Phase 2
  auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQDyn);
  auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbKDyn);
  auto* vCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbVDyn);
  auto* zCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
  auto* accBuf     = reinterpret_cast<__ubuf__ float*>(kUbAcc);

  int32_t initBuf = 0;
  int32_t cachedQkGrp = -1;
  bool outStorePending = false;
  bool zvWaitFree = false;

  for (int32_t k = 0; k < validCount; ++k) {
    const int32_t bIdx = vBi[k];
    const int32_t hv   = vHv[k];
    const int32_t hk   = vHk[k];
    const int32_t qkGrp = bIdx * NK + hk;
    const bool needQk = (qkGrp != cachedQkGrp);
    const bool hasNext = (k + 1 < validCount);

    float localDecay[kMaxS];
    float localBeta[kMaxS];
    if (!precompAll) {
      if (zvWaitFree) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        zvWaitFree = false;
      }
      int32_t oneB[1] = {bIdx};
      int32_t oneHv[1] = {hv};
      PrecomputeGatesViaMte2(1, S, NV, oneB, oneHv, aGm, bGm, localDecay, localBeta);
    }

    if (zvWaitFree) {
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      zvWaitFree = false;
    }

    const int64_t convBatchOff = static_cast<int64_t>(bIdx) * S * convDim;
    if (needQk) {
      auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
      copy_gm_to_ubuf(qBf16Tmp, convOutGm + convBatchOff + hk * kHeadDim,
                      0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
      copy_gm_to_ubuf(kBf16Tmp, convOutGm + convBatchOff + (NK + hk) * kHeadDim,
                      0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
    }
    copy_gm_to_ubuf(vCacheBf16, convOutGm + convBatchOff + (2 * NK + hv) * kHeadDim,
                    0, static_cast<uint16_t>(S), 8, convStrideBlk, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    copy_gm_to_ubuf(zCacheBf16, zGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                    0, static_cast<uint16_t>(S), 8, zOutStrideBlk, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (needQk) {
      auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
      vconv_bf162f32(qCacheFp32, qBf16Tmp, static_cast<uint8_t>(2 * S), 1, 1, 8, 4);
      vconv_bf162f32(kCacheFp32, kBf16Tmp, static_cast<uint8_t>(2 * S), 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      NormalizeQkRows<true>(S,  qCacheFp32, accBuf,
                            reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                            reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      NormalizeQkRows<false>(S, kCacheFp32, accBuf,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      cachedQkGrp = qkGrp;
    }

    __gm__ StateT* nextHInitGm = hasNext
        ? (ssmStateGm + vReadCp[k + 1] * ssmCpStride + static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
        : nullptr;

    initBuf = RunHeadRecurrent<Fla, StaticS, StateT>(
        S, initBuf,
        (k > 0),
        hasNext,
        false,
        nextHInitGm,
        qCacheFp32, kCacheFp32, vCacheBf16,
        precompAll ? (allDecay + k * S) : localDecay,
        precompAll ? (allBeta  + k * S) : localBeta,
        ssmStateOutGm + vWriteCp[k] * ssmCpStride + static_cast<int64_t>(hv) * kSsmElems,
        ssmCpStride);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (outStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = false;
    }
    BatchedRmsNormSiluMtp(S);
    if (hasNext) {
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      zvWaitFree = true;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outGm + static_cast<int64_t>(bIdx) * S * vWidth + hv * kHeadDim,
                    reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                    0, static_cast<uint16_t>(S), 8, 0, zOutStrideBlk);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    outStorePending = true;
  }

  if (outStorePending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  pipe_barrier(PIPE_ALL);
  }  // end chunkStart loop
}

}  // namespace mega_gdn_mtp_opt

#endif  // MEGA_GDN_MTP_DECODE_OPT_KERNEL_H_
