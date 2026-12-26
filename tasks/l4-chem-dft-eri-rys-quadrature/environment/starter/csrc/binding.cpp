#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_dft_eri_rys_quadrature(
    uint32_t blockDim, void* stream,
    void* sh_centers, void* sh_alpha, void* sh_coeff, void* quartets, void* out,
    int64_t N_sh, int64_t Q);

torch::Tensor dft_eri_rys_quadrature_op(
    torch::Tensor sh_centers, torch::Tensor sh_alpha,
    torch::Tensor sh_coeff, torch::Tensor quartets) {
    int64_t N_sh = sh_centers.size(0);
    int64_t Q = quartets.size(0);
    auto out = torch::empty({Q, 3, 3}, sh_centers.options().dtype(torch::kFloat32));
    if (Q == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(Q, 40));
    launch_dft_eri_rys_quadrature(
        blockDim, stream,
        sh_centers.data_ptr(), sh_alpha.data_ptr(),
        sh_coeff.data_ptr(), quartets.data_ptr(), out.data_ptr(),
        N_sh, Q);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dft_eri_rys_quadrature", &dft_eri_rys_quadrature_op, "DFT ERI (ps|ps) Rys/Boys Quadrature Ascend C");
}
