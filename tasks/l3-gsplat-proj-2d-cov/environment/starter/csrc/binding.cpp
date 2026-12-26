#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_gsplat_proj_2d_cov(
    uint32_t blockDim, void* stream,
    void* means, void* quats, void* scales, void* viewmats, void* Ks,
    void* radii, void* means2d, void* depths, void* conics, void* comps,
    int64_t C, int64_t N, int32_t W, int32_t H,
    float eps2d, float near_p, float far_p, float radius_clip);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gsplat_proj_2d_cov_op(
    torch::Tensor means, torch::Tensor quats, torch::Tensor scales,
    torch::Tensor viewmats, torch::Tensor Ks,
    int64_t image_width, int64_t image_height,
    double eps2d, double near_plane, double far_plane, double radius_clip) {
    int64_t N = means.size(0);
    int64_t C = viewmats.size(0);
    auto opts_f = means.options();
    auto opts_i = means.options().dtype(torch::kInt32);
    auto radii = torch::empty({C, N, 2}, opts_i);
    auto means2d = torch::empty({C, N, 2}, opts_f);
    auto depths = torch::empty({C, N}, opts_f);
    auto conics = torch::empty({C, N, 3}, opts_f);
    auto comps = torch::empty({C, N}, opts_f);
    if (C == 0 || N == 0) {
        return std::make_tuple(radii, means2d, depths, conics, comps);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t tiles_per_cam = (N + 63) / 64;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(C * tiles_per_cam, 40));
    launch_gsplat_proj_2d_cov(
        blockDim, stream,
        means.data_ptr(), quats.data_ptr(), scales.data_ptr(),
        viewmats.data_ptr(), Ks.data_ptr(),
        radii.data_ptr(), means2d.data_ptr(), depths.data_ptr(),
        conics.data_ptr(), comps.data_ptr(),
        C, N, static_cast<int32_t>(image_width), static_cast<int32_t>(image_height),
        static_cast<float>(eps2d), static_cast<float>(near_plane),
        static_cast<float>(far_plane), static_cast<float>(radius_clip));
    return std::make_tuple(radii, means2d, depths, conics, comps);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gsplat_proj_2d_cov", &gsplat_proj_2d_cov_op, "3DGS EWA 3D-to-2D Projection Ascend C");
}
