#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void flex_block_mask_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR kv_num_blocks, GM_ADDR kv_indices, GM_ADDR alibi_slopes, GM_ADDR out,
    int32_t B, int32_t H, int32_t S, int32_t D, int32_t n_blks, int32_t max_kv_blks, float sm_scale) {
    // Starter stub: implement Ascend C CSR Block-Sparse FlexAttention kernel here.
}

void launch_flex_block_mask_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* kv_num_blocks, void* kv_indices, void* alibi_slopes, void* out,
    int32_t B, int32_t H, int32_t S, int32_t D, int32_t n_blks, int32_t max_kv_blks, float sm_scale) {
    flex_block_mask_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(kv_num_blocks), reinterpret_cast<uint8_t*>(kv_indices),
        reinterpret_cast<uint8_t*>(alibi_slopes), reinterpret_cast<uint8_t*>(out),
        B, H, S, D, n_blks, max_kv_blks, sm_scale);
}
