<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# RowColInt8Quant design

## Arithmetic

For a finite FP16 matrix `x`, let `r[i]` be the largest absolute value in row `i` and `c[j]` the largest in column `j`. The two statistics are returned as FP32 absolute maxima. For a nonzero maximum `s`, quantize each element with

```text
ratio = fp32(127 / s)
q = int8(round_to_nearest_even(clamp(fp32(x * ratio), -127, 127)))
```

A zero maximum gives a zero result along that axis. The row path selects a zero multiplier. The column path clamps the divisor to at least `1e-20`, below the smallest positive FP16 value. The product is rounded in FP32 to an INT32 integer before conversion through FP16 to INT8. Every integer in this range is exactly representable in FP16. Rounding the product to FP16 first could change a half-integer decision.

## Device work

Both launch modes share [the Ascend C routines](aclnn/op_kernel/kernel_impl.h). Write `R = ceil(M / 64)` and `C = ceil(N / 256)`. Blocks take jobs in strides of the block count, with up to 48 vector cores.

1. A 64 × 256 tile at `(a, b)` writes 64 row maxima and 256 column maxima to separate scratch arrays at offsets `(a*C + b)*64` and `(a*C + b)*256`. Short tiles are zero-filled. Row reductions use groups of 64 columns. Column reductions halve the row count at each step.
2. The first `R` merge jobs reduce row maxima across column tiles. The other `C` jobs reduce column maxima across row tiles. Only valid elements are written to the FP32 outputs.
3. A 32 × 256 tile reads the input at `row*N + col`. It reuses the same FP16 tile for both quantizations, broadcasts the column multipliers across rows and writes both INT8 matrices in row-major order. No full-matrix transpose or FP32 workspace is needed.

The ACLNN kernel uses two `SyncAll` barriers between stages. The direct path submits three kernels to the current stream in order. Both keep the stages' on-chip buffers separate. The statistics stage uses FP16 and FP32 tiles plus vector reduction buffers. The merge stage uses two 256-element FP32 vectors. The final stage keeps both INT8 outputs, the input, scales and conversion scratch on chip.

## Storage and execution

The shared native input check queries `at_npu::native::get_npu_format` before creating descriptors or preparing direct buffers. A logically contiguous tensor may still contain packed bytes. Each ACLNN descriptor uses the ND tensor's data pointer and a descriptor offset of zero, so a slice's storage offset is applied once. The prepared path rechecks the input on each launch because the caller still owns a reference to it.

Partial maxima occupy `4*R*C*(64+256)` bytes. ACLNN also reserves the platform synchronization workspace, budgeted at 16 MiB on Ascend910_9382 with CANN 9.1.0. The caller allocates this upper bound before queueing the command. Allocating device storage inside the queue worker could wait on that same queue. The generated workspace query must fit the allocation before launch.

The binding records input use on the current stream. Fresh ACLNN outputs and scratch are allocated on that stream and follow its FIFO order. A direct plan retains its own buffers and records their stream use. Queued commands capture metadata and addresses instead of retaining entire tensor objects. The framework raises exceptions for invalid input. Native loader, descriptor and ACLNN failures use glog checks.

## Validation criteria

The NumPy reference checks both maxima bit for bit. INT8 values must match exactly on zero and tie cases. Other cases permit a difference of one only within `2e-5` of a half-integer before rounding. The device tests compare storage identities, input bits and result layouts, keep eight sets of outputs alive under allocation pressure and check recovery of live allocations after 20 calls.

The five timing cases use the original same-device comparison with FP32 reductions and two dynamic quantizations plus transpose. Only correct baselines count. The 4096 × 4096 case must match or beat the fastest one. The other four require at least 1.3× speedup. Peak live allocation is bounded by the output bytes, the workspace budget and 16 KiB of allocator rounding.
