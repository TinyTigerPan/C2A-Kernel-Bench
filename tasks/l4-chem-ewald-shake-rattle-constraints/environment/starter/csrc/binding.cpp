#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_shake_bond_constraints(
    uint32_t blockDim, void* stream,
    void* pos_old, void* pos_unconstrained, void* inv_mass,
    void* bond_pairs, void* bond_len_sq, void* pos_out,
    int64_t B, int32_t M, int32_t n_iters);

torch::Tensor shake_bond_constraints_op(
    torch::Tensor pos_old, torch::Tensor pos_unconstrained,
    torch::Tensor inv_mass, torch::Tensor bond_pairs,
    torch::Tensor bond_len_sq, int64_t n_iters) {
    int64_t B = pos_old.size(0);
    int32_t M = static_cast<int32_t>(bond_pairs.size(0));
    auto out = torch::empty({B, 4, 3}, pos_old.options().dtype(torch::kFloat32));
    if (B == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(B, 40));
    launch_shake_bond_constraints(
        blockDim, stream,
        pos_old.data_ptr(), pos_unconstrained.data_ptr(), inv_mass.data_ptr(),
        bond_pairs.data_ptr(), bond_len_sq.data_ptr(), out.data_ptr(),
        B, M, static_cast<int32_t>(n_iters));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("shake_bond_constraints", &shake_bond_constraints_op, "MD SHAKE Holonomic Bond Constraints Ascend C");
}
