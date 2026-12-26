#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void moe_align_phase1_kernel(
    GM_ADDR topk_ids, GM_ADDR expert_ids, GM_ADDR num_tokens_post_pad, GM_ADDR cumsum_ws,
    int32_t numel, int32_t num_experts, int32_t block_size, int32_t max_num_m_blocks) {
    // Starter stub
}

void launch_moe_align_block_size(
    uint32_t blockDim, void* stream,
    void* topk_ids, void* sorted_token_ids, void* expert_ids,
    void* num_tokens_post_pad, void* cumsum_ws,
    int32_t numel, int32_t num_experts, int32_t block_size,
    int32_t max_num_tokens_padded, int32_t max_num_m_blocks) {
    moe_align_phase1_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(topk_ids), reinterpret_cast<uint8_t*>(expert_ids),
        reinterpret_cast<uint8_t*>(num_tokens_post_pad), reinterpret_cast<uint8_t*>(cumsum_ws),
        numel, num_experts, block_size, max_num_m_blocks);
}
