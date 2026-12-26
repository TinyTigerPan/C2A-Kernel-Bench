#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void nv12_to_rgb_norm_kernel(
    GM_ADDR y_plane, GM_ADDR uv_plane, GM_ADDR mean, GM_ADDR inv_std, GM_ADDR out,
    int64_t B, int64_t H, int64_t W) {
    // Starter stub: implement Ascend C NV12 -> BT.709 RGB + Normalize kernel here.
}

void launch_nv12_to_rgb_norm(
    uint32_t blockDim, void* stream,
    void* y_plane, void* uv_plane, void* mean, void* inv_std, void* out,
    int64_t B, int64_t H, int64_t W) {
    nv12_to_rgb_norm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(y_plane), reinterpret_cast<uint8_t*>(uv_plane),
        reinterpret_cast<uint8_t*>(mean), reinterpret_cast<uint8_t*>(inv_std),
        reinterpret_cast<uint8_t*>(out), B, H, W);
}
