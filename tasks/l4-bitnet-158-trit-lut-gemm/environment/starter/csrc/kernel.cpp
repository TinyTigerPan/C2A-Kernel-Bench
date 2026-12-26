#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void bitnet_trit_lut_gemm_kernel(
    GM_ADDR x, GM_ADDR w_packed, GM_ADDR w_scale, GM_ADDR out,
    int64_t M, int64_t N, int64_t K) {}

void launch_bitnet_trit_lut_gemm(
    uint32_t blockDim, void* stream,
    void* x, void* w_packed, void* w_scale, void* out,
    int64_t M, int64_t N, int64_t K) {
    bitnet_trit_lut_gemm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(w_packed),
        reinterpret_cast<uint8_t*>(w_scale), reinterpret_cast<uint8_t*>(out),
        M, N, K);
}
