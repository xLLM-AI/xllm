// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include "kernel_operator.h"
#include "reshape_paged_cache/reshape_paged_cache_tiling.h"

namespace {
using namespace AscendC;
using Bytes = GlobalTensor<uint8_t>;
using Tile = LocalTensor<uint8_t>;

__aicore__ inline uint32_t pitch(uint32_t bytes) {
  return (bytes + 31) / 32 * 32;
}

__aicore__ inline void load(Tile dst,
                            Bytes src,
                            uint32_t rows,
                            uint32_t bytes,
                            uint32_t stride) {
  DataCopyExtParams params{
      static_cast<uint16_t>(rows), bytes, stride - bytes, 0, 0};
  if (stride == bytes && bytes % 32 == 0) {
    params = {1, rows * bytes, 0, 0, 0};
  }
  DataCopyPad(dst, src, params, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
}

template <bool Nz>
__aicore__ inline void store(Bytes dst,
                             Tile src,
                             uint32_t slot,
                             uint32_t page_size,
                             uint32_t width,
                             uint32_t column,
                             uint32_t bytes,
                             uint32_t rows) {
  if constexpr (Nz) {
    // One 32-byte group per feature plane, with tokens adjacent in each plane.
    const uint32_t page = slot / page_size;
    const uint32_t row = slot % page_size;
    const uint32_t page_pitch = (page_size + 15) / 16 * 16;
    const uint64_t offset =
        (uint64_t{page} * width + column) * page_pitch + row * 32;
    const uint16_t planes = static_cast<uint16_t>(bytes / 32);
    if (rows > 1) {
      // Transpose 32-byte feature groups only for consecutive slots.
      auto input = src.ReinterpretCast<uint16_t>();
      auto output = src[kCacheTileBytes / 2].ReinterpretCast<uint16_t>();
      const CopyRepeatParams transpose{
          static_cast<uint16_t>(rows), 1, 1, planes};
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      for (uint32_t i = 0; i < planes; i += 8) {
        Copy(output[i * rows * 16],
             input[i * 16],
             min(8u, planes - i) * 16,
             static_cast<uint8_t>(rows),
             transpose);
      }
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      src = src[kCacheTileBytes / 2];
    }
    DataCopyExtParams params{planes, rows * 32, 0, (page_pitch - rows) * 32, 0};
    DataCopyPad(dst[offset], src, params);
  } else {
    const uint64_t offset = uint64_t{slot} * width + column;
    DataCopyExtParams params{1, bytes * rows, 0, 0, 0};
    if (bytes % 32 != 0) {
      params = {static_cast<uint16_t>(rows), bytes, 0, 0, 0};
    }
    DataCopyPad(dst[offset], src, params);
  }
}

template <bool Nz>
class CacheWriter final {
 public:
  __aicore__ inline CacheWriter(GM_ADDR key,
                                GM_ADDR value,
                                GM_ADDR slots,
                                GM_ADDR key_cache,
                                GM_ADDR value_cache,
                                const ReshapePagedCacheTiling& data)
      : d_(data), shared_(key_cache == value_cache && key == value) {
    key_.SetGlobalBuffer(key);
    value_.SetGlobalBuffer(value);
    slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots));
    key_cache_.SetGlobalBuffer(key_cache);
    value_cache_.SetGlobalBuffer(value_cache);
  }

  __aicore__ inline void single() {
    const uint32_t token = GetBlockIdx();
    load(k_,
         key_[uint64_t{token} * d_.key_stride],
         1,
         d_.key_bytes,
         d_.key_bytes);
    if (!shared_) {
      load(v_,
           value_[uint64_t{token} * d_.value_stride],
           1,
           d_.value_bytes,
           d_.value_bytes);
    }
    SetFlag<HardEvent::MTE2_MTE3>(0);
    const int32_t slot = slots_.GetValue(token);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    if (slot >= 0 && static_cast<uint32_t>(slot) < d_.capacity) {
      store<Nz>(
          key_cache_, k_, slot, d_.page_size, d_.key_bytes, 0, d_.key_bytes, 1);
      if (!shared_) {
        store<Nz>(value_cache_,
                  v_,
                  slot,
                  d_.page_size,
                  d_.value_bytes,
                  0,
                  d_.value_bytes,
                  1);
      }
    }
  }

  __aicore__ inline void run() {
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t base = d_.tokens / cores;
    const uint32_t extra = d_.tokens % cores;
    uint32_t token = core * base + min(core, extra);
    uint32_t remaining = base + (core < extra);
    while (remaining) {
      const uint32_t rows = min(remaining, d_.tile_rows);
      DataCopyExtParams map_params{1, rows * 4, 0, 0, 0};
      DataCopyPad(map_,
                  slots_[token],
                  map_params,
                  DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
      SetFlag<HardEvent::MTE2_S>(0);
      // Rows larger than one UB bank are split along the feature axis.
      for (uint64_t offset = 0; offset < max(d_.key_bytes, d_.value_bytes);
           offset += kCacheTileBytes) {
        const uint32_t column = static_cast<uint32_t>(offset);
        const uint32_t k = column < d_.key_bytes
                               ? min(d_.key_bytes - column, kCacheTileBytes)
                               : 0;
        const uint32_t v = !shared_ && column < d_.value_bytes
                               ? min(d_.value_bytes - column, kCacheTileBytes)
                               : 0;
        if (k) {
          load(k_,
               key_[uint64_t{token} * d_.key_stride + column],
               rows,
               k,
               d_.key_stride);
        }
        if (v) {
          load(v_,
               value_[uint64_t{token} * d_.value_stride + column],
               rows,
               v,
               d_.value_stride);
        }
        SetFlag<HardEvent::MTE2_MTE3>(0);
        if (column == 0) {
          WaitFlag<HardEvent::MTE2_S>(0);
        }
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        write_rows(rows, column, k, v);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
      }
      token += rows;
      remaining -= rows;
    }
  }

 private:
  __aicore__ inline void write_rows(uint32_t rows,
                                    uint32_t column,
                                    uint32_t k,
                                    uint32_t v) {
    uint32_t i = 0;
    while (i < rows) {
      const int32_t slot = map_.GetValue(i);
      if (slot < 0 || static_cast<uint32_t>(slot) >= d_.capacity) {
        ++i;
        continue;
      }
      uint32_t limit = min(rows - i, d_.capacity - static_cast<uint32_t>(slot));
      if constexpr (Nz) {
        // A run cannot span two physical pages in NZ layout.
        limit = min(limit, d_.page_size - slot % d_.page_size);
      }
      uint32_t count = 1;
      while (count < limit && static_cast<uint32_t>(map_.GetValue(i + count)) ==
                                  static_cast<uint32_t>(slot) + count) {
        ++count;
      }
      if (k) {
        store<Nz>(key_cache_,
                  k_[i * pitch(k)],
                  slot,
                  d_.page_size,
                  d_.key_bytes,
                  column,
                  k,
                  count);
      }
      if (v) {
        store<Nz>(value_cache_,
                  v_[i * pitch(v)],
                  slot,
                  d_.page_size,
                  d_.value_bytes,
                  column,
                  v,
                  count);
      }
      i += count;
    }
  }

  const ReshapePagedCacheTiling& d_;
  bool shared_;
  Bytes key_, value_, key_cache_, value_cache_;
  GlobalTensor<int32_t> slots_;
  Tile k_{TPosition::VECIN, 0, kCacheTileBytes};
  Tile v_{TPosition::VECIN, kCacheTileBytes, kCacheTileBytes};
  LocalTensor<int32_t> map_{TPosition::VECIN,
                            2 * kCacheTileBytes,
                            kCacheTileBytes / 32};
};
}  // namespace

extern "C" __global__ __aicore__ void xllm_kernel_reshape_paged_cache(
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR slots,
    GM_ADDR /*key_cache*/,
    GM_ADDR /*value_cache*/,
    GM_ADDR key_out,
    GM_ADDR value_out,
    GM_ADDR /*workspace*/,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(ReshapePagedCacheTiling);
  GET_TILING_DATA_WITH_STRUCT(ReshapePagedCacheTiling, data, tiling);
  if (TILING_KEY_IS(0)) {
    CacheWriter<false>(key, value, slots, key_out, value_out, data).single();
  } else if (TILING_KEY_IS(1)) {
    CacheWriter<false>(key, value, slots, key_out, value_out, data).run();
  } else if (TILING_KEY_IS(2)) {
    CacheWriter<true>(key, value, slots, key_out, value_out, data).single();
  } else if (TILING_KEY_IS(3)) {
    CacheWriter<true>(key, value, slots, key_out, value_out, data).run();
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
