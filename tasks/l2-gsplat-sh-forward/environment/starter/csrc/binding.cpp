#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_gsplat_sh_forward(
    uint32_t blockDim, void* stream,
    void* dirs, void* coeffs, void* colors, int64_t N);

torch::Tensor gsplat_sh_forward_op(torch::Tensor dirs, torch::Tensor coeffs) {
    int64_t N = dirs.size(0);
    auto colors = torch::empty({N, 3}, dirs.options());
    if (N == 0) return colors;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t tiles = (N + 63) / 64;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(tiles, 40));
    launch_gsplat_sh_forward(blockDim, stream, dirs.data_ptr(), coeffs.data_ptr(), colors.data_ptr(), N);
    return colors;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gsplat_sh_forward", &gsplat_sh_forward_op, "3DGS Degree-3 SH Forward Ascend C");
}
