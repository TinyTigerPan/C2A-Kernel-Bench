#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_sinkhorn_prep(
    uint32_t blockDim, void* stream,
    void* pts, void* log_w, void* pts_scaled, void* pts_t, void* base_bias, void* src_bias,
    int64_t B, int64_t N, int64_t D, float eps);

void launch_sinkhorn_lse_step(
    uint32_t blockDim, void* stream,
    void* src_scaled, void* src_bias,
    void* dst_t, void* pot_dst, void* dst_base_bias, void* pot_src_out,
    int64_t B, int64_t N_src, int64_t N_dst, int64_t D, float eps);

std::tuple<torch::Tensor, torch::Tensor> sinkhorn_log_ot_forward_op(
    torch::Tensor x, torch::Tensor y,
    torch::Tensor log_a, torch::Tensor log_b,
    double eps, int64_t n_iters) {
    TORCH_CHECK(x.dim() == 3 && y.dim() == 3, "Expected 3D point clouds [B, N, D]");
    int64_t B = x.size(0), N = x.size(1), D = x.size(2), M = y.size(1);
    TORCH_CHECK(D == 16 || D == 32 || D == 64, "Expected D in {16, 32, 64}");
    auto f = torch::zeros({B, N}, x.options());
    auto g = torch::zeros({B, M}, x.options());
    if (B == 0 || N == 0 || M == 0 || n_iters <= 0) return std::make_tuple(f, g);

    auto opts = x.options();
    auto x_sc = torch::empty({B, N, D}, opts);
    auto y_sc = torch::empty({B, M, D}, opts);
    auto x_t = torch::empty({B, D, N}, opts);
    auto y_t = torch::empty({B, D, M}, opts);
    auto x_base = torch::empty({B, N}, opts);
    auto y_base = torch::empty({B, M}, opts);
    auto x_sb = torch::empty({B, N}, opts);
    auto y_sb = torch::empty({B, M}, opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    float eps_f = static_cast<float>(eps);
    uint32_t pxBlocks = static_cast<uint32_t>(std::min<int64_t>(B * ((N + 63) / 64), 40));
    uint32_t pyBlocks = static_cast<uint32_t>(std::min<int64_t>(B * ((M + 63) / 64), 40));
    launch_sinkhorn_prep(
        pxBlocks, stream,
        x.data_ptr(), log_a.data_ptr(), x_sc.data_ptr(), x_t.data_ptr(), x_base.data_ptr(), x_sb.data_ptr(),
        B, N, D, eps_f);
    launch_sinkhorn_prep(
        pyBlocks, stream,
        y.data_ptr(), log_b.data_ptr(), y_sc.data_ptr(), y_t.data_ptr(), y_base.data_ptr(), y_sb.data_ptr(),
        B, M, D, eps_f);

    uint32_t fBlocks = static_cast<uint32_t>(std::min<int64_t>(B * ((N + 31) / 32), 40));
    uint32_t gBlocks = static_cast<uint32_t>(std::min<int64_t>(B * ((M + 31) / 32), 40));

    for (int64_t it = 0; it < n_iters; ++it) {
        launch_sinkhorn_lse_step(
            fBlocks, stream,
            x_sc.data_ptr(), x_sb.data_ptr(),
            y_t.data_ptr(), g.data_ptr(), y_base.data_ptr(), f.data_ptr(),
            B, N, M, D, eps_f);
        launch_sinkhorn_lse_step(
            gBlocks, stream,
            y_sc.data_ptr(), y_sb.data_ptr(),
            x_t.data_ptr(), f.data_ptr(), x_base.data_ptr(), g.data_ptr(),
            B, M, N, D, eps_f);
    }
    return std::make_tuple(f, g);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sinkhorn_log_ot_forward", &sinkhorn_log_ot_forward_op,
          "Flash-Sinkhorn Multi-Iteration Log-Domain Optimal Transport");
}
