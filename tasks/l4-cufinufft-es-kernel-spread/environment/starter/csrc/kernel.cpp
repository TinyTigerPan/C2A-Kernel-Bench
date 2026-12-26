#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void cufinufft_es_spread_3d_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR c_re, GM_ADDR c_im,
    GM_ADDR grid_re, GM_ADDR grid_im,
    int32_t M, int32_t N, float beta, int32_t w) {
    // Starter stub: implement Ascend C 3D ES Kernel Spreading here.
}

void launch_cufinufft_es_spread_3d(
    uint32_t blockDim, void* stream,
    void* x, void* y, void* z, void* c_re, void* c_im,
    void* grid_re, void* grid_im,
    int32_t M, int32_t N, float beta, int32_t w) {
    cufinufft_es_spread_3d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y),
        reinterpret_cast<uint8_t*>(z), reinterpret_cast<uint8_t*>(c_re),
        reinterpret_cast<uint8_t*>(c_im), reinterpret_cast<uint8_t*>(grid_re),
        reinterpret_cast<uint8_t*>(grid_im), M, N, beta, w);
}
