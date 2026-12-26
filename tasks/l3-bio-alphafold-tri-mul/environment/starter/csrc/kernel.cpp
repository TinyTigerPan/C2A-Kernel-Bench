#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void triangle_mul_outgoing_kernel(
    GM_ADDR a_proj, GM_ADDR a_gate, GM_ADDR b_proj, GM_ADDR b_gate,
    GM_ADDR out_gate, GM_ADDR ln_w, GM_ADDR ln_b, GM_ADDR out,
    int64_t B, int64_t N, int64_t C, float eps) {
    // Starter stub: implement Ascend C fused Triangle Multiplicative Update kernel here.
}

void launch_triangle_mul_outgoing(
    uint32_t blockDim, void* stream,
    void* a_proj, void* a_gate, void* b_proj, void* b_gate,
    void* out_gate, void* ln_w, void* ln_b, void* out,
    int64_t B, int64_t N, int64_t C, float eps) {
    triangle_mul_outgoing_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a_proj), reinterpret_cast<uint8_t*>(a_gate),
        reinterpret_cast<uint8_t*>(b_proj), reinterpret_cast<uint8_t*>(b_gate),
        reinterpret_cast<uint8_t*>(out_gate), reinterpret_cast<uint8_t*>(ln_w),
        reinterpret_cast<uint8_t*>(ln_b), reinterpret_cast<uint8_t*>(out),
        B, N, C, eps);
}
