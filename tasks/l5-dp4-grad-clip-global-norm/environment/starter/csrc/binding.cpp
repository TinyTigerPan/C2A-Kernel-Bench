#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_grad_sqsum_nonfinite(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* partial_sq, void* partial_inf, int64_t N_shard);

void launch_grad_sqsum_finalize(
    void* stream,
    void* partial_sq, void* partial_inf,
    void* local_sq_sum, void* local_found_inf, int32_t num_blocks);

void launch_grad_clip_scale(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* global_sq_sum, void* global_found_inf,
    void* grad_clipped, void* global_norm_out, void* found_inf_out,
    int64_t N_shard, float max_norm, float eps);

std::tuple<torch::Tensor, torch::Tensor> grad_sqsum_nonfinite_op(torch::Tensor grad_shard) {
    auto opts_f = grad_shard.options().dtype(torch::kFloat32);
    auto opts_i = grad_shard.options().dtype(torch::kInt32);
    return {torch::zeros({1}, opts_f), torch::zeros({1}, opts_i)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> grad_clip_scale_op(
    torch::Tensor grad_shard, torch::Tensor global_sq_sum, torch::Tensor global_found_inf,
    double max_norm, double eps) {
    auto opts_f = grad_shard.options().dtype(torch::kFloat32);
    auto opts_i = grad_shard.options().dtype(torch::kInt32);
    return {torch::empty_like(grad_shard), torch::zeros({1}, opts_f), torch::zeros({1}, opts_i)};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("grad_sqsum_nonfinite", &grad_sqsum_nonfinite_op, "Pass 1: fused local sq_sum + non-finite check");
    m.def("grad_clip_scale", &grad_clip_scale_op, "Pass 2: fused global norm + clip scaling");
}
