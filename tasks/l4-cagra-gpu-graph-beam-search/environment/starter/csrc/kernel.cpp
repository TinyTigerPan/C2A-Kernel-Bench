#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void cagra_beam_search_kernel(
    GM_ADDR queries, GM_ADDR dataset, GM_ADDR graph, GM_ADDR seeds,
    GM_ADDR out_ids, GM_ADDR out_dists,
    int32_t Q, int32_t N, int32_t D, int32_t deg,
    int32_t topk, int32_t beam_w, int32_t max_iters) {
    // Starter stub: implement Ascend C CAGRA Graph Beam Search here.
}

void launch_cagra_beam_search(
    uint32_t blockDim, void* stream,
    void* queries, void* dataset, void* graph, void* seeds,
    void* out_ids, void* out_dists,
    int32_t Q, int32_t N, int32_t D, int32_t deg,
    int32_t topk, int32_t beam_w, int32_t max_iters) {
    cagra_beam_search_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(queries), reinterpret_cast<uint8_t*>(dataset),
        reinterpret_cast<uint8_t*>(graph), reinterpret_cast<uint8_t*>(seeds),
        reinterpret_cast<uint8_t*>(out_ids), reinterpret_cast<uint8_t*>(out_dists),
        Q, N, D, deg, topk, beam_w, max_iters);
}
