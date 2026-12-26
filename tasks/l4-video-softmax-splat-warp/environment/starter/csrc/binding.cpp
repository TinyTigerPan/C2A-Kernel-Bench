#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_video_softmax_splat_warp(
    uint32_t blockDim, void* stream,
    void* img, void* flow, void* metric, void* out,
    int32_t B, int32_t C, int32_t H, int32_t W);

torch::Tensor video_softmax_splat_warp_op(
    torch::Tensor img,
    torch::Tensor flow,
    torch::Tensor metric) {
    TORCH_CHECK(img.dim() == 4 && flow.dim() == 4 && metric.dim() == 4, "Expected 4D tensors");
    int32_t B = static_cast<int32_t>(img.size(0));
    int32_t C = static_cast<int32_t>(img.size(1));
    int32_t H = static_cast<int32_t>(img.size(2));
    int32_t W = static_cast<int32_t>(img.size(3));
    TORCH_CHECK(W <= 2048, "Supported width bound: W <= 2048");
    auto out = torch::empty_like(img);
    if (B == 0 || C == 0 || H == 0 || W == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B * H, 40));
    launch_video_softmax_splat_warp(
        blockDim, stream,
        img.data_ptr(), flow.data_ptr(), metric.data_ptr(), out.data_ptr(),
        B, C, H, W);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("video_softmax_splat_warp", &video_softmax_splat_warp_op, "Video Softmax Splatting Warp Ascend C");
}
