#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fsm_bitmask_top_p_kernel(
    GM_ADDR logits, GM_ADDR bitmask, GM_ADDR probs,
    int32_t B, int32_t V, int32_t bm_stride,
    float top_p, float inv_temp) {
    // Starter stub: implement Ascend C FSM Bitmask + Softmax + Top-P here.
}

void launch_fsm_bitmask_top_p(
    uint32_t blockDim, void* stream,
    void* logits, void* bitmask, void* probs,
    int32_t B, int32_t V, int32_t bm_stride,
    float top_p, float inv_temp) {
    fsm_bitmask_top_p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(logits), reinterpret_cast<uint8_t*>(bitmask),
        reinterpret_cast<uint8_t*>(probs),
        B, V, bm_stride, top_p, inv_temp);
}
