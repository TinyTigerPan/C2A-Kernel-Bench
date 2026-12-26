#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void video_softmax_splat_warp_kernel(
    GM_ADDR img, GM_ADDR flow, GM_ADDR metric, GM_ADDR out,
    int32_t B, int32_t C, int32_t H, int32_t W) {
    // Starter stub: implement Ascend C deterministic forward bilinear softmax splatting here.
}

void launch_video_softmax_splat_warp(
    uint32_t blockDim, void* stream,
    void* img, void* flow, void* metric, void* out,
    int32_t B, int32_t C, int32_t H, int32_t W) {
    video_softmax_splat_warp_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(img), reinterpret_cast<uint8_t*>(flow),
        reinterpret_cast<uint8_t*>(metric), reinterpret_cast<uint8_t*>(out),
        B, C, H, W);
}
