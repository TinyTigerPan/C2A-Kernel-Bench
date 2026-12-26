#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void inkling2_conv_mix_kernel(
    GM_ADDR x, GM_ADDR cache, GM_ADDR conv_weight,
    GM_ADDR positions, GM_ADDR seq_idx, GM_ADDR slots,
    GM_ADDR block_table, GM_ADDR query_start,
    GM_ADDR residual, GM_ADDR addend, GM_ADDR conv_out,
    GM_ADDR stack, GM_ADDR last, GM_ADDR queries, GM_ADDR norm_weight, GM_ADDR out,
    int64_t T, int64_t D, int64_t N_stack, int64_t Q,
    int64_t num_blocks, int64_t num_heads, int64_t block_size, int64_t head_dim,
    int64_t num_reqs, int64_t max_blocks,
    int64_t stream_offset, int64_t stream_width,
    int32_t has_res, int32_t has_add, int32_t has_last, int32_t has_norm,
    float conv_scale, float eps, float norm_eps) {
    // Starter stub: implement Ascend C Inkling2 Fused Paged Conv + AttnRes Mix + RMSNorm here.
}

void launch_inkling2_conv_mix(
    uint32_t blockDim, void* stream,
    void* x, void* cache, void* conv_weight,
    void* positions, void* seq_idx, void* slots,
    void* block_table, void* query_start,
    void* residual, void* addend, void* conv_out,
    void* stack, void* last, void* queries, void* norm_weight, void* out,
    int64_t T, int64_t D, int64_t N_stack, int64_t Q,
    int64_t num_blocks, int64_t num_heads, int64_t block_size, int64_t head_dim,
    int64_t num_reqs, int64_t max_blocks,
    int64_t stream_offset, int64_t stream_width,
    int32_t has_res, int32_t has_add, int32_t has_last, int32_t has_norm,
    float conv_scale, float eps, float norm_eps) {
    inkling2_conv_mix_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(cache),
        reinterpret_cast<uint8_t*>(conv_weight), reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(seq_idx), reinterpret_cast<uint8_t*>(slots),
        reinterpret_cast<uint8_t*>(block_table), reinterpret_cast<uint8_t*>(query_start),
        reinterpret_cast<uint8_t*>(residual), reinterpret_cast<uint8_t*>(addend),
        reinterpret_cast<uint8_t*>(conv_out), reinterpret_cast<uint8_t*>(stack),
        reinterpret_cast<uint8_t*>(last), reinterpret_cast<uint8_t*>(queries),
        reinterpret_cast<uint8_t*>(norm_weight), reinterpret_cast<uint8_t*>(out),
        T, D, N_stack, Q, num_blocks, num_heads, block_size, head_dim,
        num_reqs, max_blocks, stream_offset, stream_width,
        has_res, has_add, has_last, has_norm, conv_scale, eps, norm_eps);
}
