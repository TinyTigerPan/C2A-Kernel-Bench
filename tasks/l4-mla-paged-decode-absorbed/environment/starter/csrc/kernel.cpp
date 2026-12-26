#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void mla_paged_decode_absorbed_kernel(
    GM_ADDR q_nope, GM_ADDR q_pe, GM_ADDR ckv_cache, GM_ADDR kpe_cache,
    GM_ADDR page_table, GM_ADDR seq_lens, GM_ADDR out,
    int64_t B, int64_t H, int64_t num_pages, int64_t page_size, int64_t max_pages,
    int32_t h_blk, float sm_scale) {
    // Starter stub: implement Ascend C Absorbed MLA Paged Decode here.
}

void launch_mla_paged_decode_absorbed(
    uint32_t blockDim, void* stream,
    void* q_nope, void* q_pe, void* ckv_cache, void* kpe_cache,
    void* page_table, void* seq_lens, void* out,
    int64_t B, int64_t H, int64_t num_pages, int64_t page_size, int64_t max_pages,
    int32_t h_blk, float sm_scale) {
    mla_paged_decode_absorbed_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_nope), reinterpret_cast<uint8_t*>(q_pe),
        reinterpret_cast<uint8_t*>(ckv_cache), reinterpret_cast<uint8_t*>(kpe_cache),
        reinterpret_cast<uint8_t*>(page_table), reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(out),
        B, H, num_pages, page_size, max_pages, h_blk, sm_scale);
}
