#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cmath>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_nerfacc_octree_raymarch(
    uint32_t blockDim, void* stream,
    void* rays_o, void* rays_d, void* t_min, void* t_max,
    void* occ_bitfield, void* aabb,
    void* t_starts, void* t_ends, void* n_samples,
    int32_t R, int32_t G, float step_size, int32_t max_steps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> nerfacc_octree_raymarch_op(
    torch::Tensor rays_o,
    torch::Tensor rays_d,
    torch::Tensor t_min,
    torch::Tensor t_max,
    torch::Tensor occ_bitfield,
    torch::Tensor aabb,
    double step_size,
    int64_t max_steps) {
    int32_t R = static_cast<int32_t>(rays_o.size(0));
    int64_t total_vox = occ_bitfield.numel() * 8;
    int32_t G = static_cast<int32_t>(std::llround(std::cbrt(static_cast<double>(total_vox))));
    TORCH_CHECK(max_steps >= 0, "max_steps must be non-negative");
    if (R == 0 || max_steps == 0) {
        auto t_starts = torch::zeros({R, max_steps}, rays_o.options().dtype(torch::kFloat32));
        auto t_ends = torch::zeros({R, max_steps}, rays_o.options().dtype(torch::kFloat32));
        auto n_samples = torch::zeros({R}, rays_o.options().dtype(torch::kInt32));
        return {t_starts, t_ends, n_samples};
    }
    auto t_starts = torch::empty({R, max_steps}, rays_o.options().dtype(torch::kFloat32));
    auto t_ends = torch::empty({R, max_steps}, rays_o.options().dtype(torch::kFloat32));
    auto n_samples = torch::empty({R}, rays_o.options().dtype(torch::kInt32));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(R, 40));
    launch_nerfacc_octree_raymarch(
        blockDim, stream,
        rays_o.data_ptr(), rays_d.data_ptr(), t_min.data_ptr(), t_max.data_ptr(),
        occ_bitfield.data_ptr(), aabb.data_ptr(),
        t_starts.data_ptr(), t_ends.data_ptr(), n_samples.data_ptr(),
        R, G, static_cast<float>(step_size), static_cast<int32_t>(max_steps));
    return {t_starts, t_ends, n_samples};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("nerfacc_octree_raymarch", &nerfacc_octree_raymarch_op, "NeRFAcc 3D Occupancy DDA Raymarch Ascend C");
}
