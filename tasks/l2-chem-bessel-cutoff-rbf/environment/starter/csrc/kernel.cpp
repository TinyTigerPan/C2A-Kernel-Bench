#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void bessel_cutoff_rbf_kernel(
    GM_ADDR pos, GM_ADDR edge_idx, GM_ADDR rbf_out, GM_ADDR dist_out,
    int64_t N, int64_t E, float r_cut, int32_t n_rbf, int32_t p) {
    // Starter stub: implement Ascend C fused Bessel + Polynomial Cutoff RBF kernel here.
}

void launch_bessel_cutoff_rbf(
    uint32_t blockDim, void* stream,
    void* pos, void* edge_idx, void* rbf_out, void* dist_out,
    int64_t N, int64_t E, float r_cut, int32_t n_rbf, int32_t p) {
    bessel_cutoff_rbf_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(edge_idx),
        reinterpret_cast<uint8_t*>(rbf_out), reinterpret_cast<uint8_t*>(dist_out),
        N, E, r_cut, n_rbf, p);
}
