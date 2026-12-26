#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_spconv_submanifold_3d(
    uint32_t blockDim, void* stream,
    void* features, void* weight, void* bias, void* neighbor_idx, void* out,
    int32_t N, int32_t C_in, int32_t C_out);

torch::Tensor spconv_submanifold_3d_op(
    torch::Tensor features, torch::Tensor weight, torch::Tensor bias, torch::Tensor neighbor_idx) {
    int32_t N = static_cast<int32_t>(features.size(0));
    int32_t C_in = static_cast<int32_t>(features.size(1));
    int32_t C_out = static_cast<int32_t>(weight.size(2));
    auto out = torch::empty({N, C_out}, features.options());
    if (N == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tiles = (N + 31) / 32;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(tiles, 40));
    launch_spconv_submanifold_3d(
        blockDim, stream,
        features.data_ptr(), weight.data_ptr(), bias.data_ptr(), neighbor_idx.data_ptr(), out.data_ptr(),
        N, C_in, C_out);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("spconv_submanifold_3d", &spconv_submanifold_3d_op, "3D Submanifold Sparse Conv Ascend C");
}
