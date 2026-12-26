#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_batched_thomas_tridiag(
    uint32_t blockDim, void* stream,
    void* dl, void* d, void* du, void* rhs, void* x,
    int32_t B, int32_t N);

torch::Tensor batched_thomas_tridiag_op(
    torch::Tensor dl,
    torch::Tensor d,
    torch::Tensor du,
    torch::Tensor rhs) {
    int32_t B = static_cast<int32_t>(d.size(0));
    int32_t N = static_cast<int32_t>(d.size(1));
    auto x = torch::empty_like(rhs);
    if (B == 0 || N == 0) return x;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t numTiles = (B + 31) / 32;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(numTiles, 40));
    launch_batched_thomas_tridiag(
        blockDim, stream,
        dl.data_ptr(), d.data_ptr(), du.data_ptr(), rhs.data_ptr(), x.data_ptr(),
        B, N);
    return x;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("batched_thomas_tridiag", &batched_thomas_tridiag_op, "Batched Thomas Tridiagonal Solver Ascend C");
}
