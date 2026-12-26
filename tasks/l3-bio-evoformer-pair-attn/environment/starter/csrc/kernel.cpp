#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void evoformer_pair_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR pair_bias, GM_ADDR mask, GM_ADDR gate, GM_ADDR out,
    int64_t B, int64_t H, int64_t N, int64_t D, float scale) {
    // Starter stub: implement Ascend C Evoformer Pair-Biased Gated Attention kernel here.
}

void launch_evoformer_pair_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* pair_bias, void* mask, void* gate, void* out,
    int64_t B, int64_t H, int64_t N, int64_t D, float scale) {
    evoformer_pair_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v), reinterpret_cast<uint8_t*>(pair_bias),
        reinterpret_cast<uint8_t*>(mask), reinterpret_cast<uint8_t*>(gate),
        reinterpret_cast<uint8_t*>(out), B, H, N, D, scale);
}
