#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void gsplat_tile_rasterize_kernel(
    GM_ADDR means2d, GM_ADDR conics, GM_ADDR colors, GM_ADDR opacities,
    GM_ADDR tile_offsets, GM_ADDR flatten_ids, GM_ADDR background,
    GM_ADDR render_colors, GM_ADDR render_alphas,
    int64_t N, int64_t n_isects, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
    // Starter stub: implement Ascend C 3DGS 16x16 Tile Rasterizer here.
}

void launch_gsplat_tile_rasterize(
    uint32_t blockDim, void* stream,
    void* means2d, void* conics, void* colors, void* opacities,
    void* tile_offsets, void* flatten_ids, void* background,
    void* render_colors, void* render_alphas,
    int64_t N, int64_t n_isects, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
    gsplat_tile_rasterize_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(conics),
        reinterpret_cast<uint8_t*>(colors), reinterpret_cast<uint8_t*>(opacities),
        reinterpret_cast<uint8_t*>(tile_offsets), reinterpret_cast<uint8_t*>(flatten_ids),
        reinterpret_cast<uint8_t*>(background), reinterpret_cast<uint8_t*>(render_colors),
        reinterpret_cast<uint8_t*>(render_alphas),
        N, n_isects, H, W, grid_h, grid_w);
}
