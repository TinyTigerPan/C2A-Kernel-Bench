#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void hilbert_3d_kernel(
    GM_ADDR points, GM_ADDR aabb_min, GM_ADDR aabb_max, GM_ADDR hilbert_keys,
    int32_t N, int32_t bits) {
    // TODO: Implement 3D AABB quantization, Skilling (2004) AxestoTranspose,
    // and 60-bit 3D bit-interleaving.
}

void launch_hilbert_3d(
    uint32_t blockDim, void* stream,
    void* points, void* aabb_min, void* aabb_max, void* hilbert_keys,
    int32_t N, int32_t bits) {
    hilbert_3d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(points),
        reinterpret_cast<uint8_t*>(aabb_min),
        reinterpret_cast<uint8_t*>(aabb_max),
        reinterpret_cast<uint8_t*>(hilbert_keys),
        N, bits);
}
