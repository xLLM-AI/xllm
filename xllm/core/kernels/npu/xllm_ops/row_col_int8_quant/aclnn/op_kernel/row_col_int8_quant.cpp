/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// The CANN source package installs these headers next to the device entry.
#include "kernel_impl.h"
#include "row_col_int8_quant_tiling.h"

extern "C" __global__ __aicore__ void row_col_int8_quant(GM_ADDR x,
                                                         GM_ADDR q_row,
                                                         GM_ADDR q_col,
                                                         GM_ADDR row_max,
                                                         GM_ADDR col_max,
                                                         GM_ADDR workspace,
                                                         GM_ADDR tiling) {
  REGISTER_TILING_DEFAULT(RowColInt8QuantTilingData);
  GET_TILING_DATA(t, tiling);
  SetSysWorkspace(workspace);
  GM_ADDR partial_rows = GetUserWorkspace(workspace);
  const uint64_t tiles = ((t.rows + 63) / 64) * ((t.cols + 255) / 256);
  GM_ADDR partial_cols = partial_rows + tiles * 64 * sizeof(float);
  {
    RowColStatsKernel stats;
    stats.init(x, partial_rows, partial_cols, t.rows, t.cols);
    stats.process();
  }
  SyncAll();
  row_col_merge_tiles(
      partial_rows, partial_cols, row_max, col_max, t.rows, t.cols);
  SyncAll();
  {
    RowColQuantKernel quant;
    quant.init(x, row_max, col_max, q_row, q_col, t.rows, t.cols);
    quant.process();
  }
}
