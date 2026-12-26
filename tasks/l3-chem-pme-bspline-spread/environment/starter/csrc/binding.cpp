#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_pme_bspline_spread(
    uint32_t blockDim, void* stream,
    void* coords, void* charges, void* grid,
    int32_t M, int32_t Ng);

torch::Tensor pme_bspline_spread_op(
    torch::Tensor coords,
    torch::Tensor charges,
    int64_t grid_size) {
    int32_t M = static_cast<int32_t>(coords.size(0));
    int32_t Ng = static_cast<int32_t>(grid_size);
    auto grid = torch::empty({Ng, Ng, Ng}, coords.options().dtype(torch::kFloat32));
    if (M == 0) {
        grid.zero_();
        return grid;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(Ng < 40 ? Ng : 40);
    if (blockDim == 0) blockDim = 1;
    launch_pme_bspline_spread(
        blockDim, stream,
        coords.data_ptr(), charges.data_ptr(), grid.data_ptr(), M, Ng);
    return grid;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("pme_bspline_spread", &pme_bspline_spread_op, "OpenMM PME B-Spline Order-4 Spread Ascend C");
}
