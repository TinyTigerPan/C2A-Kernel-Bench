#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void speculative_tree_verify_attn_kernel(
    GM_ADDR q, GM_ADDR k_ctx, GM_ADDR v_ctx, GM_ADDR k_tree, GM_ADDR v_tree,
    GM_ADDR tree_mask_bits, GM_ADDR out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t S_ctx, int32_t T_tree,
    int32_t D, int32_t n_words, float sm_scale) {
    // Starter stub: implement Ascend C Speculative Tree Verification Attention here.
}

void launch_speculative_tree_verify_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k_ctx, void* v_ctx, void* k_tree, void* v_tree,
    void* tree_mask_bits, void* out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t S_ctx, int32_t T_tree,
    int32_t D, int32_t n_words, float sm_scale) {
    speculative_tree_verify_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k_ctx),
        reinterpret_cast<uint8_t*>(v_ctx), reinterpret_cast<uint8_t*>(k_tree),
        reinterpret_cast<uint8_t*>(v_tree), reinterpret_cast<uint8_t*>(tree_mask_bits),
        reinterpret_cast<uint8_t*>(out),
        B, H_q, H_kv, S_ctx, T_tree, D, n_words, sm_scale);
}
