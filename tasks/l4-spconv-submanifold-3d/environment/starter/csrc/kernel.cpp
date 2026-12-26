#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void spconv_submanifold_3d_kernel(
    GM_ADDR features, GM_ADDR weight, GM_ADDR bias, GM_ADDR neighbor_idx, GM_ADDR out,
    int32_t N, int32_t C_in, int32_t C_out) {
    // Starter stub: implement Ascend C 3D Submanifold Sparse Convolution here.
}

void launch_spconv_submanifold_3d(
    uint32_t blockDim, void* stream,
    void* features, void* weight, void* bias, void* neighbor_idx, void* out,
    int32_t N, int32_t C_in, int32_t C_out) {
    spconv_submanifold_3d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(features), reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(bias), reinterpret_cast<uint8_t*>(neighbor_idx),
        reinterpret_cast<uint8_t*>(out), N, C_in, C_out);
}
