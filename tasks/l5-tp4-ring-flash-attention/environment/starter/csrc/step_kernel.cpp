#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void ring_attn_step_kernel(
    GM_ADDR Q, GM_ADDR K, GM_ADDR V,
    GM_ADDR O, GM_ADDR M, GM_ADDR L,
    int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_ring_attn_step(uint32_t blockDim, void* stream,
                           void* Q, void* K, void* V,
                           void* O, void* M, void* L,
                           int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale) {
    ring_attn_step_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(Q), reinterpret_cast<uint8_t*>(K), reinterpret_cast<uint8_t*>(V),
        reinterpret_cast<uint8_t*>(O), reinterpret_cast<uint8_t*>(M), reinterpret_cast<uint8_t*>(L),
        BH, S_q, S_k, D, sm_scale);
}
