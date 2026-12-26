#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_equivariant_cg_tp(
    uint32_t blockDim, void* stream,
    void* x, void* sh, void* w, void* src_idx, void* row_ptr, void* out,
    int64_t N_nodes, int64_t E, int64_t C);

torch::Tensor equivariant_cg_tp_op(
    torch::Tensor x,
    torch::Tensor sh,
    torch::Tensor w,
    torch::Tensor src_idx,
    torch::Tensor row_ptr) {
    int64_t N_nodes = x.size(0);
    int64_t C = x.size(1);
    int64_t E = sh.size(0);
    auto out = torch::empty({N_nodes, C, 9}, x.options().dtype(torch::kFloat32));
    if (N_nodes == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(N_nodes, 40));
    launch_equivariant_cg_tp(
        blockDim, stream,
        x.data_ptr(), sh.data_ptr(), w.data_ptr(),
        src_idx.data_ptr(), row_ptr.data_ptr(), out.data_ptr(),
        N_nodes, E, C);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("equivariant_cg_tp", &equivariant_cg_tp_op, "O(3)-Equivariant l_max=2 CG Tensor Product CSR Conv Ascend C");
}
