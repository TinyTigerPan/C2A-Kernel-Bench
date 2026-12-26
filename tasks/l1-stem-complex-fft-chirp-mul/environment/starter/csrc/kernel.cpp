#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void complex_matched_filter_power_kernel(
    GM_ADDR x_re, GM_ADDR x_im, GM_ADDR h_re, GM_ADDR h_im, GM_ADDR window,
    GM_ADDR z_re, GM_ADDR z_im, GM_ADDR power,
    int64_t B, int64_t N) {
    // Starter stub: implement Ascend C Complex Matched Filter + Window + Power kernel here.
}

void launch_complex_matched_filter_power(
    uint32_t blockDim, void* stream,
    void* x_re, void* x_im, void* h_re, void* h_im, void* window,
    void* z_re, void* z_im, void* power,
    int64_t B, int64_t N) {
    complex_matched_filter_power_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_re), reinterpret_cast<uint8_t*>(x_im),
        reinterpret_cast<uint8_t*>(h_re), reinterpret_cast<uint8_t*>(h_im),
        reinterpret_cast<uint8_t*>(window), reinterpret_cast<uint8_t*>(z_re),
        reinterpret_cast<uint8_t*>(z_im), reinterpret_cast<uint8_t*>(power),
        B, N);
}
