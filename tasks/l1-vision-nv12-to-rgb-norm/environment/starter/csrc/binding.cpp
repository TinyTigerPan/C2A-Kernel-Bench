#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

void launch_nv12_to_rgb_norm(
    uint32_t blockDim, void* stream,
    void* y_plane, void* uv_plane, void* mean, void* inv_std, void* out,
    int64_t B, int64_t H, int64_t W);

torch::Tensor nv12_to_rgb_norm_op(
    torch::Tensor y_plane,
    torch::Tensor uv_plane,
    torch::Tensor mean,
    torch::Tensor inv_std) {
    int64_t B = y_plane.size(0);
    int64_t H = y_plane.size(1);
    int64_t W = y_plane.size(2);
    auto out = torch::empty({B, 3, H, W}, y_plane.options().dtype(torch::kFloat16));
    int64_t total_row_pairs = B * (H / 2);
    if (total_row_pairs == 0 || W == 0) {
        return out;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_row_pairs, 40));
    launch_nv12_to_rgb_norm(
        blockDim, stream,
        y_plane.data_ptr(), uv_plane.data_ptr(),
        mean.data_ptr(), inv_std.data_ptr(),
        out.data_ptr(), B, H, W);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("nv12_to_rgb_norm", &nv12_to_rgb_norm_op, "Fused NV12 to RGB + Normalize (FP16 NCHW) Ascend C");
}
