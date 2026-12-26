#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_hdrnet_bilateral_grid_slice(
    uint32_t blockDim, void* stream,
    void* grid, void* guide, void* img, void* out,
    int32_t B, int32_t D_g, int32_t H_g, int32_t W_g, int32_t H, int32_t W);

torch::Tensor hdrnet_bilateral_grid_slice_op(
    torch::Tensor grid,
    torch::Tensor guide,
    torch::Tensor img) {
    int32_t B   = static_cast<int32_t>(grid.size(0));
    int32_t D_g = static_cast<int32_t>(grid.size(2));
    int32_t H_g = static_cast<int32_t>(grid.size(3));
    int32_t W_g = static_cast<int32_t>(grid.size(4));
    int32_t H   = static_cast<int32_t>(img.size(2));
    int32_t W   = static_cast<int32_t>(img.size(3));
    auto out = torch::empty_like(img);
    if (B == 0 || H == 0 || W == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B * H, 40));
    launch_hdrnet_bilateral_grid_slice(
        blockDim, stream,
        grid.data_ptr(), guide.data_ptr(), img.data_ptr(), out.data_ptr(),
        B, D_g, H_g, W_g, H, W);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("hdrnet_bilateral_grid_slice", &hdrnet_bilateral_grid_slice_op, "HDRNet Bilateral Grid Slice Ascend C");
}
