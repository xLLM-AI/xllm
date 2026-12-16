<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# Row and column INT8 quantization

`RowColInt8Quant` computes two independent INT8 quantizations of one FP16 matrix on Ascend 910C. The operator builds separately from the xLLM runtime. Its [design](DESIGN.md) covers rounding, tiling, workspace and stream ownership.

## Interface

Pass a list or tuple containing one finite FP16 NPU tensor with contiguous ND storage. The matrix has shape `[M, N]` with `1 ≤ M ≤ 4096` and even `2 ≤ N ≤ 4096`. Attributes must be empty or omitted. Strided slices and packed storage such as FRACTAL_NZ are rejected. A contiguous ND slice may have a nonzero storage offset.

| Result in return order | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `q_row` | `[M, N]` | INT8 | Quantized using row maxima |
| `q_col` | `[M, N]` | INT8 | Quantized using column maxima, in input order |
| `row_max` | `[M]` | FP32 | Absolute maximum of each row |
| `col_max` | `[N]` | FP32 | Absolute maximum of each column |

```python
import torch
import torch_npu

import solution

x = torch.randn((65, 258), dtype=torch.float16, device="npu")
q_row, q_col, row_max, col_max = solution.run([x], {})
direct = solution.run_direct([x], {})
prepared = solution.prepare([x], {})
outputs = prepared.run()
```

`run` uses the generated two-stage ACLNN API. Each invocation returns four fresh, independently allocated tensors. `run_direct` launches the same three stages separately for cross-checking. `prepare` retains the input, outputs and workspace for repeated direct launches. `prepared.run()` and `prepared()` reuse those outputs. Copy any result you need to retain before calling the plan again. Use one plan per stream and leave tensor metadata unchanged.

## Build and run

Use an Ascend 910C host (Ascend910_9382, aarch64) with CANN 9.1.0, PyTorch 2.10.0, torch_npu 2.10.0.post4, Python 3.12, NumPy 2.2.6 and pytest. The build also requires CMake 3.19 or later, a C++17 compiler and glog with its CMake package. Include the glog prefix in `CMAKE_PREFIX_PATH` if it is installed outside the default search paths.

Run these commands in this directory with one visible NPU. Adjust the CANN location for your installation.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash build.sh
export ASCEND_CUSTOM_OPP_PATH="$PWD/aclnn_install/vendors/community_task2${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
./build/run_aclnn_example 0
python3 -m pytest -q -s tests/test_reference.py tests/npu_checks.py
```

The script builds in an ASCII-only temporary directory, copies the installer, native libraries and example to `build/`, and installs the operator in `aclnn_install/`. Both directories are local build products. Rebuild after changing the sources.

## Tests

- `python3 -m pytest -q tests/test_reference.py` needs only CPU PyTorch, NumPy and pytest. It checks the frozen case definitions, reference arithmetic, tolerance and Python argument errors.
- `tests/npu_checks.py` requires the built extension and an NPU. It checks 27 public inputs, 12 nonzero-offset inputs, invalid metadata at each entry point, packed storage, output independence, stream lifetimes, memory and timing. Use `-k fractal_nz` for the packed-layout regression alone.
- The five performance cases measure fresh-output ACLNN calls after 50 warmups, with five rounds of 200 calls. The test prints each round in microseconds per call and compares the median with the fastest numerically valid baseline on the same device. Run timing tests on an otherwise idle device.
