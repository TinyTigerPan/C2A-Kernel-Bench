#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void kimi_k3_attn_res_kernel(
    GM_ADDR prefix, GM_ADDR delta, GM_ADDR blocks,
    GM_ADDR norm_w, GM_ADDR qk_w, GM_ADDR out_norm_w, GM_ADDR output,
    int64_t M, int64_t max_blocks, int64_t num_blocks, int64_t block_write_idx,
    int32_t has_delta, int32_t has_out_norm, float eps, float out_eps) {
    // Starter stub: implement Ascend C Kimi-K3 AttnRes kernel here.
}

void launch_kimi_k3_attn_res(
    uint32_t blockDim, void* stream,
    void* prefix, void* delta, void* blocks,
    void* norm_w, void* qk_w, void* out_norm_w, void* output,
    int64_t M, int64_t max_blocks, int64_t num_blocks, int64_t block_write_idx,
    int32_t has_delta, int32_t has_out_norm, float eps, float out_eps) {
    kimi_k3_attn_res_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(prefix), reinterpret_cast<uint8_t*>(delta),
        reinterpret_cast<uint8_t*>(blocks), reinterpret_cast<uint8_t*>(norm_w),
        reinterpret_cast<uint8_t*>(qk_w), reinterpret_cast<uint8_t*>(out_norm_w),
        reinterpret_cast<uint8_t*>(output),
        M, max_blocks, num_blocks, block_write_idx,
        has_delta, has_out_norm, eps, out_eps);
}
