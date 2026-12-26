#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_complex_matched_filter_power(
    uint32_t blockDim, void* stream,
    void* x_re, void* x_im, void* h_re, void* h_im, void* window,
    void* z_re, void* z_im, void* power,
    int64_t B, int64_t N);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> complex_matched_filter_power_op(
    torch::Tensor x_re,
    torch::Tensor x_im,
    torch::Tensor h_re,
    torch::Tensor h_im,
    torch::Tensor window) {
    int64_t B = x_re.size(0);
    int64_t N = x_re.size(1);
    auto z_re = torch::empty_like(x_re);
    auto z_im = torch::empty_like(x_im);
    auto power = torch::empty_like(x_re);
    if (B == 0 || N == 0) {
        return std::make_tuple(z_re, z_im, power);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(B, 40));
    launch_complex_matched_filter_power(
        blockDim, stream,
        x_re.data_ptr(), x_im.data_ptr(),
        h_re.data_ptr(), h_im.data_ptr(), window.data_ptr(),
        z_re.data_ptr(), z_im.data_ptr(), power.data_ptr(),
        B, N);
    return std::make_tuple(z_re, z_im, power);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("complex_matched_filter_power", &complex_matched_filter_power_op, "Fused Complex Matched Filter + Window + Power Ascend C");
}
