#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void csr_edge_softmax_kernel(
    GM_ADDR row_ptr_gm,
    GM_ADDR logits_gm,
    GM_ADDR probs_gm,
    int32_t N,
    int32_t E,
    int32_t H) {
    // TODO: Implement tiled streaming Ascend C CSR edge softmax kernel.
    (void)row_ptr_gm;
    (void)logits_gm;
    (void)probs_gm;
    (void)N;
    (void)E;
    (void)H;
}

void launch_csr_edge_softmax(
    uint32_t blockDim,
    void* stream,
    uint8_t* row_ptr_gm,
    uint8_t* logits_gm,
    uint8_t* probs_gm,
    int32_t N,
    int32_t E,
    int32_t H) {
    csr_edge_softmax_kernel<<<blockDim, nullptr, stream>>>(
        row_ptr_gm, logits_gm, probs_gm, N, E, H);
}
