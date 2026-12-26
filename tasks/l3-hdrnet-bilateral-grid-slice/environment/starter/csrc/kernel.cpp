#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void hdrnet_bilateral_grid_slice_kernel(
    GM_ADDR grid, GM_ADDR guide, GM_ADDR img, GM_ADDR out,
    int32_t B, int32_t D_g, int32_t H_g, int32_t W_g, int32_t H, int32_t W) {
    // Starter stub: implement Ascend C fused bilateral grid trilinear slicing + 3x4 affine apply here.
}

void launch_hdrnet_bilateral_grid_slice(
    uint32_t blockDim, void* stream,
    void* grid, void* guide, void* img, void* out,
    int32_t B, int32_t D_g, int32_t H_g, int32_t W_g, int32_t H, int32_t W) {
    hdrnet_bilateral_grid_slice_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grid), reinterpret_cast<uint8_t*>(guide),
        reinterpret_cast<uint8_t*>(img), reinterpret_cast<uint8_t*>(out),
        B, D_g, H_g, W_g, H, W);
}
