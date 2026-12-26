#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_fem_hexahedral_stiffness(
    uint32_t blockDim, void* stream,
    void* u_elem, void* B_1d, void* D_1d, void* q_data, void* v_elem,
    int32_t E, int32_t P, int32_t Q);

torch::Tensor fem_hexahedral_stiffness_op(
    torch::Tensor u_elem,
    torch::Tensor B_1d,
    torch::Tensor D_1d,
    torch::Tensor q_data) {
    int32_t E = static_cast<int32_t>(u_elem.size(0));
    int32_t P = static_cast<int32_t>(u_elem.size(1));
    int32_t Q = static_cast<int32_t>(B_1d.size(0));
    auto opts = u_elem.options().dtype(torch::kFloat32);
    auto v_elem = torch::empty({E, P, P, P}, opts);
    if (E == 0 || P == 0 || Q == 0) return v_elem;
    auto u_c = u_elem.contiguous();
    auto b_c = B_1d.contiguous();
    auto d_c = D_1d.contiguous();
    auto q_c = q_data.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(E, 40));
    launch_fem_hexahedral_stiffness(
        blockDim, stream,
        u_c.data_ptr(), b_c.data_ptr(), d_c.data_ptr(), q_c.data_ptr(), v_elem.data_ptr(),
        E, P, Q);
    return v_elem;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fem_hexahedral_stiffness", &fem_hexahedral_stiffness_op, "3D Hexahedral Spectral Element Matrix-Free Stiffness Ascend C");
}
