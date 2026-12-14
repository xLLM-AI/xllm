<!-- Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. -->

# Gated DeltaNet prefill on Ascend A2 and A3

[The triangular solver](op_kernel/tri_inverse_impl.cpp) inverts eight
16 × 16 diagonal blocks of each 128 × 128 tile before merging them.
Repeated keys, a large update gate and little decay can make the powers
of a strictly triangular block D large. Rounding those powers to FP16
loses the low bits needed for cancellation. Merging the blocks then
amplifies the error.

For each approximate inverse X of I + D, apply one Newton–Schulz step
before the first merge. Accumulate R = I − X − DX in FP32, reuse the
FP16 power buffer for R, then accumulate X + XR in FP32.

[The repeated-key test](../../../../tests/python/test_npu_gdn_mtp_numerics.py)
compares the gated outputs, convolution history and final state against
single-token decode across two full tiles and a one-token tail.
