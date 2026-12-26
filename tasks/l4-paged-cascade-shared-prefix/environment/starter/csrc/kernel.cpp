#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void paged_cascade_shared_prefix_kernel(
    GM_ADDR q, GM_ADDR prefix_k, GM_ADDR prefix_v,
    GM_ADDR suffix_k_cache, GM_ADDR suffix_v_cache,
    GM_ADDR page_table, GM_ADDR suffix_lens, GM_ADDR out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t D,
    int32_t S_pre, int32_t num_pages, int32_t page_size, int32_t max_pages,
    float sm_scale) {
    // Starter stub: implement Ascend C Two-Level Paged Cascade Shared-Prefix Attention here.
}

void launch_paged_cascade_shared_prefix(
    uint32_t blockDim, void* stream,
    void* q, void* prefix_k, void* prefix_v,
    void* suffix_k_cache, void* suffix_v_cache,
    void* page_table, void* suffix_lens, void* out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t D,
    int32_t S_pre, int32_t num_pages, int32_t page_size, int32_t max_pages,
    float sm_scale) {
    paged_cascade_shared_prefix_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(prefix_k),
        reinterpret_cast<uint8_t*>(prefix_v), reinterpret_cast<uint8_t*>(suffix_k_cache),
        reinterpret_cast<uint8_t*>(suffix_v_cache), reinterpret_cast<uint8_t*>(page_table),
        reinterpret_cast<uint8_t*>(suffix_lens), reinterpret_cast<uint8_t*>(out),
        B, H_q, H_kv, D, S_pre, num_pages, page_size, max_pages, sm_scale);
}
