#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_gsplat_tile_rasterize(
    uint32_t blockDim, void* stream,
    void* means2d, void* conics, void* colors, void* opacities,
    void* tile_offsets, void* flatten_ids, void* background,
    void* render_colors, void* render_alphas,
    int64_t N, int64_t n_isects, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w);

std::tuple<torch::Tensor, torch::Tensor> gsplat_tile_rasterize_op(
    torch::Tensor means2d, torch::Tensor conics, torch::Tensor colors, torch::Tensor opacities,
    torch::Tensor tile_offsets, torch::Tensor flatten_ids, torch::Tensor background,
    int64_t image_height, int64_t image_width) {
    int32_t H = static_cast<int32_t>(image_height);
    int32_t W = static_cast<int32_t>(image_width);
    int32_t grid_h = (H + 15) / 16;
    int32_t grid_w = (W + 15) / 16;
    int64_t num_tiles = static_cast<int64_t>(grid_h) * grid_w;
    auto rc = torch::empty({H, W, 3}, colors.options());
    auto ra = torch::empty({H, W}, colors.options());
    if (H == 0 || W == 0 || num_tiles == 0) {
        return std::make_tuple(rc, ra);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(num_tiles, 40));
    launch_gsplat_tile_rasterize(
        blockDim, stream,
        means2d.data_ptr(), conics.data_ptr(), colors.data_ptr(), opacities.data_ptr(),
        tile_offsets.data_ptr(), flatten_ids.data_ptr(), background.data_ptr(),
        rc.data_ptr(), ra.data_ptr(),
        means2d.size(0), flatten_ids.size(0), H, W, grid_h, grid_w);
    return std::make_tuple(rc, ra);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gsplat_tile_rasterize", &gsplat_tile_rasterize_op, "3DGS Tile Rasterizer Ascend C");
}
