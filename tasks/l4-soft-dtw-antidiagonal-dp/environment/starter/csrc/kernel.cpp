#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void softdtw_prep_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR x_t, GM_ADDR y_rev_t,
    int64_t B, int64_t N, int64_t M, int64_t D) {}

extern "C" __global__ __aicore__ void softdtw_wavefront_kernel(
    GM_ADDR x_t, GM_ADDR y_rev_t, GM_ADDR out,
    int64_t B, int64_t N, int64_t M, int64_t D, float gamma) {}

void launch_softdtw_prep(
    uint32_t blockDim, void* stream,
    void* x, void* y, void* x_t, void* y_rev_t,
    int64_t B, int64_t N, int64_t M, int64_t D) {
    softdtw_prep_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y),
        reinterpret_cast<uint8_t*>(x_t), reinterpret_cast<uint8_t*>(y_rev_t),
        B, N, M, D);
}

void launch_softdtw_wavefront(
    uint32_t blockDim, void* stream,
    void* x_t, void* y_rev_t, void* out,
    int64_t B, int64_t N, int64_t M, int64_t D, float gamma) {
    softdtw_wavefront_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_t), reinterpret_cast<uint8_t*>(y_rev_t),
        reinterpret_cast<uint8_t*>(out), B, N, M, D, gamma);
}
