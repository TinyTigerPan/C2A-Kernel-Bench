#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void deepseek_v4_qnorm_rope_kv_kernel(
    GM_ADDR q, GM_ADDR kv, GM_ADDR k_cache,
    GM_ADDR slot_mapping, GM_ADDR position_ids, GM_ADDR cos_sin_cache,
    int64_t N, int64_t N_insert, int64_t H, int64_t cache_block_size,
    int64_t num_blocks, int64_t max_pos,
    int32_t apply_q_norm, float eps) {
    // Starter stub: implement Ascend C DeepSeek-V4 QNorm + RoPE + Paged KV Insert here.
}

void launch_deepseek_v4_qnorm_rope_kv(
    uint32_t blockDim, void* stream,
    void* q, void* kv, void* k_cache,
    void* slot_mapping, void* position_ids, void* cos_sin_cache,
    int64_t N, int64_t N_insert, int64_t H, int64_t cache_block_size,
    int64_t num_blocks, int64_t max_pos,
    int32_t apply_q_norm, float eps) {
    deepseek_v4_qnorm_rope_kv_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(kv),
        reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(slot_mapping),
        reinterpret_cast<uint8_t*>(position_ids), reinterpret_cast<uint8_t*>(cos_sin_cache),
        N, N_insert, H, cache_block_size, num_blocks, max_pos, apply_q_norm, eps);
}
