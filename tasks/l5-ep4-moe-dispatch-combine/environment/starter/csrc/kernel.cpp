#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void moe_gather_pack_kernel(
    GM_ADDR x, GM_ADDR src_tok_idx, GM_ADDR send_buf, int64_t num_tokens, int64_t H) {
    // Starter stub
}

extern "C" __global__ __aicore__ void moe_expert_silu_scale_kernel(
    GM_ADDR recv_buf, GM_ADDR local_expert_ids, GM_ADDR w_scale, GM_ADDR w_bias,
    GM_ADDR y_out, int64_t num_recv, int64_t H) {
    // Starter stub
}

extern "C" __global__ __aicore__ void moe_weighted_combine_kernel(
    GM_ADDR ret_buf, GM_ADDR inv_order, GM_ADDR topk_weights, GM_ADDR out,
    int64_t M, int64_t K, int64_t H) {
    // Starter stub
}

void launch_moe_gather_pack(uint32_t blockDim, void* stream,
                            void* x, void* src_tok_idx, void* send_buf,
                            int64_t num_tokens, int64_t H) {
    moe_gather_pack_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(src_tok_idx),
        reinterpret_cast<uint8_t*>(send_buf), num_tokens, H);
}

void launch_moe_expert_silu_scale(uint32_t blockDim, void* stream,
                                  void* recv_buf, void* local_expert_ids,
                                  void* w_scale, void* w_bias, void* y_out,
                                  int64_t num_recv, int64_t H) {
    moe_expert_silu_scale_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(recv_buf), reinterpret_cast<uint8_t*>(local_expert_ids),
        reinterpret_cast<uint8_t*>(w_scale), reinterpret_cast<uint8_t*>(w_bias),
        reinterpret_cast<uint8_t*>(y_out), num_recv, H);
}

void launch_moe_weighted_combine(uint32_t blockDim, void* stream,
                                 void* ret_buf, void* inv_order,
                                 void* topk_weights, void* out,
                                 int64_t M, int64_t K, int64_t H) {
    moe_weighted_combine_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(ret_buf), reinterpret_cast<uint8_t*>(inv_order),
        reinterpret_cast<uint8_t*>(topk_weights), reinterpret_cast<uint8_t*>(out),
        M, K, H);
}
