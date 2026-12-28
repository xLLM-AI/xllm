// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::npu {

at::Tensor quant_matmul(const at::Tensor& x1,
                        const at::Tensor& x2,
                        const bool transpose2,
                        const at::Tensor& scale,
                        const c10::optional<at::Tensor>& offset,
                        const c10::optional<at::Tensor>& pertoken_scale,
                        const c10::optional<at::Tensor>& bias,
                        c10::optional<at::ScalarType> output_dtype);

torch::Tensor quant_matmul_out(
    const torch::Tensor& x1,
    const torch::Tensor& x2,
    const bool transpose2,
    const torch::Tensor& scale,
    const std::optional<torch::Tensor>& offset,
    const std::optional<torch::Tensor>& pertoken_scale,
    const std::optional<torch::Tensor>& bias,
    std::optional<torch::ScalarType> output_dtype,
    torch::Tensor& output);

std::tuple<at::Tensor, c10::optional<at::Tensor>> dynamic_quant(
    const at::Tensor& input,
    const c10::optional<at::Tensor>& smooth_scales,
    const c10::optional<at::Tensor>& group_index,
    c10::optional<at::ScalarType> dst_type);

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_pre(
    const at::Tensor& x,
    const at::Tensor& hc_fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double norm_eps,
    double hc_eps);

at::Tensor hc_pre_inv_rms(const at::Tensor& x, double epsilon);

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_pre_sinkhorn(
    const at::Tensor& mixes,
    const at::Tensor& rsqrt,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& x,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double hc_eps);

at::Tensor hc_post(const at::Tensor& x,
                   const at::Tensor& residual,
                   const at::Tensor& post,
                   const at::Tensor& comb);

void npu_inplace_partial_rotary_mul(torch::Tensor& x,
                                    const torch::Tensor& r1,
                                    const torch::Tensor& r2,
                                    c10::string_view rotary_mode,
                                    at::IntArrayRef partial_slice);

void scatter_nd_update(torch::Tensor& var,
                       const torch::Tensor& indices,
                       const torch::Tensor& updates);

}  // namespace xllm::kernel::npu
