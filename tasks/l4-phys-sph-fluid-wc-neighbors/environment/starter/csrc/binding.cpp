#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace py = pybind11;

void launch_sph_fluid_wendland_c2(
    uint32_t blockDim, void* stream,
    void* pos, void* vel, void* mass, void* nbr_idx,
    void* rho_out, void* pr2_buf, void* accel_out,
    int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos, float alpha_visc);

std::vector<torch::Tensor> sph_fluid_wendland_c2_op(
    torch::Tensor pos, torch::Tensor vel, torch::Tensor mass, torch::Tensor nbr_idx,
    double h, double rho0, double c0, double gamma_eos, double alpha_visc) {
    int64_t N = pos.size(0);
    int32_t K = static_cast<int32_t>(nbr_idx.size(1));
    auto rho = torch::empty({N}, pos.options().dtype(torch::kFloat32));
    auto accel = torch::empty({N, 3}, pos.options().dtype(torch::kFloat32));
    if (N == 0) return {rho, accel};
    auto pr2 = torch::empty({N}, pos.options().dtype(torch::kFloat32));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(N, 40));
    launch_sph_fluid_wendland_c2(
        blockDim, stream,
        pos.data_ptr(), vel.data_ptr(), mass.data_ptr(), nbr_idx.data_ptr(),
        rho.data_ptr(), pr2.data_ptr(), accel.data_ptr(),
        N, K, static_cast<float>(h), static_cast<float>(rho0),
        static_cast<float>(c0), static_cast<float>(gamma_eos), static_cast<float>(alpha_visc));
    return {rho, accel};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sph_fluid_wendland_c2", &sph_fluid_wendland_c2_op, "SPH 3D Wendland-C2 Density + EOS + Momentum Ascend C");
}
