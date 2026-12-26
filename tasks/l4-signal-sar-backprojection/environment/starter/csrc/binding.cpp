#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_sar_backprojection(
    uint32_t blockDim, void* stream,
    void* pulses_re, void* pulses_im, void* plat_pos,
    void* img_x, void* img_y, void* img_re, void* img_im,
    int32_t N_pixels, int32_t N_pulses, int32_t N_range,
    float r0, float inv_dr, float k_phase);

std::tuple<torch::Tensor, torch::Tensor> sar_backprojection_op(
    torch::Tensor pulses_re, torch::Tensor pulses_im,
    torch::Tensor plat_pos, torch::Tensor img_x, torch::Tensor img_y,
    double r0, double dr, double k_phase) {
    int32_t H = static_cast<int32_t>(img_x.size(0));
    int32_t W = static_cast<int32_t>(img_x.size(1));
    int32_t N_pixels = H * W;
    int32_t N_pulses = static_cast<int32_t>(pulses_re.size(0));
    int32_t N_range = static_cast<int32_t>(pulses_re.size(1));
    auto opts = img_x.options().dtype(torch::kFloat32);
    auto img_re = torch::empty({H, W}, opts);
    auto img_im = torch::empty({H, W}, opts);
    if (N_pixels == 0 || N_pulses == 0 || N_range < 2) return {img_re, img_im};
    auto pr_c = pulses_re.contiguous();
    auto pi_c = pulses_im.contiguous();
    auto pp_c = plat_pos.contiguous();
    auto ix_c = img_x.contiguous();
    auto iy_c = img_y.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tiles = (N_pixels + 255) / 256;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(tiles, 40));
    if (blockDim < 1u) blockDim = 1u;
    launch_sar_backprojection(
        blockDim, stream,
        pr_c.data_ptr(), pi_c.data_ptr(), pp_c.data_ptr(),
        ix_c.data_ptr(), iy_c.data_ptr(), img_re.data_ptr(), img_im.data_ptr(),
        N_pixels, N_pulses, N_range,
        static_cast<float>(r0), static_cast<float>(1.0 / dr), static_cast<float>(k_phase));
    return {img_re, img_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sar_backprojection", &sar_backprojection_op, "SAR 2D Time-Domain Backprojection Ascend C");
}
