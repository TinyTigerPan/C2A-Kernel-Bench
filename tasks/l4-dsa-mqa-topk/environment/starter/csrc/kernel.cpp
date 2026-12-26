#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void dsa_mqa_topk_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR scales, GM_ADDR weights,
    GM_ADDR starts, GM_ADDR ends, GM_ADDR out_idx, GM_ADDR scores_ws,
    int64_t rows, int64_t keys, int32_t topk) {
    // Starter stub: implement Ascend C DSA Fused MQA Indexer + Top-K here.
}

void launch_dsa_mqa_topk(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* scales, void* weights,
    void* starts, void* ends, void* out_idx, void* scores_ws,
    int64_t rows, int64_t keys, int32_t topk) {
    dsa_mqa_topk_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(scales), reinterpret_cast<uint8_t*>(weights),
        reinterpret_cast<uint8_t*>(starts), reinterpret_cast<uint8_t*>(ends),
        reinterpret_cast<uint8_t*>(out_idx), reinterpret_cast<uint8_t*>(scores_ws),
        rows, keys, topk);
}
