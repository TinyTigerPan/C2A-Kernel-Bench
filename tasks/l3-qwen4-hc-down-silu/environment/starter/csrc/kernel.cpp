#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void qwen4_hc_down_silu_kernel(
    GM_ADDR lowrank, GM_ADDR inj_out, GM_ADDR xn, GM_ADDR w_down,
    int64_t M, int64_t HD, int64_t R) {
    // Starter stub: implement Ascend C Qwen4 HC Down-Proj + SiLU + Split kernel here.
}

void launch_qwen4_hc_down_silu(
    uint32_t blockDim, void* stream,
    void* lowrank, void* inj_out, void* xn, void* w_down,
    int64_t M, int64_t HD, int64_t R) {
    qwen4_hc_down_silu_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(lowrank), reinterpret_cast<uint8_t*>(inj_out),
        reinterpret_cast<uint8_t*>(xn), reinterpret_cast<uint8_t*>(w_down),
        M, HD, R);
}
