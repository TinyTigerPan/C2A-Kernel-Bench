#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void moe_grouped_topk_noaux_kernel(
    GM_ADDR logits, GM_ADDR bias, GM_ADDR out_w, GM_ADDR out_ids,
    int64_t M, float scaling_factor) {
    // Starter stub: implement fused Ascend C No-Aux-Loss Grouped Top-K here.
}

void launch_moe_grouped_topk_noaux(
    uint32_t blockDim, void* stream,
    void* logits, void* bias, void* out_w, void* out_ids,
    int64_t M, float scaling_factor) {
    moe_grouped_topk_noaux_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(logits), reinterpret_cast<uint8_t*>(bias),
        reinterpret_cast<uint8_t*>(out_w), reinterpret_cast<uint8_t*>(out_ids),
        M, scaling_factor);
}
