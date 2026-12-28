// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::npu {

torch::Tensor quant_matmul(const torch::Tensor& x1,
                           const torch::Tensor& x2,
                           const bool transpose2,
                           const torch::Tensor& scale,
                           const std::optional<torch::Tensor>& offset,
                           const std::optional<torch::Tensor>& pertoken_scale,
                           const std::optional<torch::Tensor>& bias,
                           std::optional<at::ScalarType> output_dtype);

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

std::tuple<torch::Tensor, std::optional<torch::Tensor>> dynamic_quant(
    const torch::Tensor& input,
    const std::optional<torch::Tensor>& smooth_scales,
    const std::optional<torch::Tensor>& group_index,
    std::optional<at::ScalarType> dst_type);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hc_pre(
    const torch::Tensor& x,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double norm_eps,
    double hc_eps);

torch::Tensor hc_pre_inv_rms(const torch::Tensor& x, double epsilon);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hc_pre_sinkhorn(
    const torch::Tensor& mixes,
    const torch::Tensor& rsqrt,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& x,
    int64_t hc_mult,
    int64_t hc_sinkhorn_iters,
    double hc_eps);

torch::Tensor hc_post(const torch::Tensor& x,
                      const torch::Tensor& residual,
                      const torch::Tensor& post,
                      const torch::Tensor& comb);

void npu_inplace_partial_rotary_mul(torch::Tensor& x,
                                    const torch::Tensor& r1,
                                    const torch::Tensor& r2,
                                    c10::string_view rotary_mode,
                                    at::IntArrayRef partial_slice);

void scatter_nd_update(torch::Tensor& var,
                       const torch::Tensor& indices,
                       const torch::Tensor& updates);

}  // namespace xllm::kernel::npu
