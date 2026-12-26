#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void ring_attn_finalize_kernel(
    GM_ADDR O, GM_ADDR L, GM_ADDR out_bf16,
    int64_t total_rows, int64_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_ring_attn_finalize(uint32_t blockDim, void* stream,
                               void* O, void* L, void* out_bf16,
                               int64_t total_rows, int64_t D) {
    ring_attn_finalize_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(O), reinterpret_cast<uint8_t*>(L), reinterpret_cast<uint8_t*>(out_bf16),
        total_rows, D);
}
