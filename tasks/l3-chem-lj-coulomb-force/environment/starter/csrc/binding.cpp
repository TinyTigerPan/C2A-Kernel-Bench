#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_lj_coulomb_force(
    uint32_t blockDim, void* stream,
    void* pos, void* charges, void* sigma, void* epsilon, void* nbr_idx,
    void* forces, void* energy,
    int64_t N, int32_t max_nbr,
    float box_x, float box_y, float box_z,
    float rcut, float k_rf, float c_rf, float coulomb_const);

std::pair<torch::Tensor, torch::Tensor> lj_coulomb_force_op(
    torch::Tensor pos,
    torch::Tensor charges,
    torch::Tensor sigma,
    torch::Tensor epsilon,
    torch::Tensor nbr_idx,
    torch::Tensor box,
    double rcut,
    double k_rf,
    double c_rf,
    double coulomb_const) {
    int64_t N = pos.size(0);
    int32_t max_nbr = static_cast<int32_t>(nbr_idx.size(1));
    auto opts = pos.options().dtype(torch::kFloat32);
    auto forces = torch::empty({N, 3}, opts);
    auto energy = torch::empty({N}, opts);
    if (N == 0) return {forces, energy};
    auto box_cpu = box.to(torch::kCPU).contiguous();
    const float* bp = box_cpu.data_ptr<float>();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(N, 40));
    launch_lj_coulomb_force(
        blockDim, stream,
        pos.data_ptr(), charges.data_ptr(), sigma.data_ptr(), epsilon.data_ptr(), nbr_idx.data_ptr(),
        forces.data_ptr(), energy.data_ptr(),
        N, max_nbr, bp[0], bp[1], bp[2],
        static_cast<float>(rcut), static_cast<float>(k_rf),
        static_cast<float>(c_rf), static_cast<float>(coulomb_const));
    return {forces, energy};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("lj_coulomb_force", &lj_coulomb_force_op, "OpenMM LJ 12-6 + Reaction-Field Coulomb Force Ascend C");
}
