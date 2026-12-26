#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fused_qk_rmsnorm_scale_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR q_weight, GM_ADDR k_weight,
    GM_ADDR q_out, GM_ADDR k_out,
    int64_t M, int64_t Hq, int64_t Hk, int64_t D,
    float scale, float eps) {
    // Starter stub: implement Ascend C Fused QK-RMSNorm + Q-Scale kernel here.
}

void launch_fused_qk_rmsnorm_scale(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* q_weight, void* k_weight,
    void* q_out, void* k_out,
    int64_t M, int64_t Hq, int64_t Hk, int64_t D,
    float scale, float eps) {
    fused_qk_rmsnorm_scale_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(q_weight), reinterpret_cast<uint8_t*>(k_weight),
        reinterpret_cast<uint8_t*>(q_out), reinterpret_cast<uint8_t*>(k_out),
        M, Hq, Hk, D, scale, eps);
}
