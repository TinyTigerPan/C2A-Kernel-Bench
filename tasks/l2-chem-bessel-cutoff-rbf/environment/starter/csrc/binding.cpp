#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_bessel_cutoff_rbf(
    uint32_t blockDim, void* stream,
    void* pos, void* edge_idx, void* rbf_out, void* dist_out,
    int64_t N, int64_t E, float r_cut, int32_t n_rbf, int32_t p);

std::pair<torch::Tensor, torch::Tensor> bessel_cutoff_rbf_op(
    torch::Tensor pos,
    torch::Tensor edge_index,
    double r_cut,
    int64_t n_rbf,
    int64_t p) {
    int64_t N = pos.size(0);
    int64_t E = edge_index.size(1);
    auto opts = pos.options().dtype(torch::kFloat32);
    auto rbf_out = torch::empty({E, n_rbf}, opts);
    auto dist_out = torch::empty({E}, opts);
    if (E == 0) return {rbf_out, dist_out};
    auto edge_i32 = (edge_index.scalar_type() == torch::kInt32)
        ? edge_index.contiguous()
        : edge_index.to(torch::kInt32).contiguous();
    auto pos_c = pos.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>((E + 127) / 128, 40));
    if (blockDim == 0) blockDim = 1;
    launch_bessel_cutoff_rbf(
        blockDim, stream,
        pos_c.data_ptr(), edge_i32.data_ptr(),
        rbf_out.data_ptr(), dist_out.data_ptr(),
        N, E, static_cast<float>(r_cut),
        static_cast<int32_t>(n_rbf), static_cast<int32_t>(p));
    return {rbf_out, dist_out};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("bessel_cutoff_rbf", &bessel_cutoff_rbf_op, "Fused Bessel + Polynomial Cutoff RBF Ascend C");
}
