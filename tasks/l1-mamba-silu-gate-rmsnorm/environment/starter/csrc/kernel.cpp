#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void mamba_silu_gate_rmsnorm_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR out,
    int64_t M, int64_t N, int64_t group_size,
    int32_t norm_before_gate, float eps) {
    // Starter stub: implement Ascend C Mamba SiLU-Gated RMSNorm kernel here.
}

void launch_mamba_silu_gate_rmsnorm(
    uint32_t blockDim, void* stream,
    void* x, void* z, void* weight, void* out,
    int64_t M, int64_t N, int64_t group_size,
    int32_t norm_before_gate, float eps) {
    mamba_silu_gate_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(weight), reinterpret_cast<uint8_t*>(out),
        M, N, group_size, norm_before_gate, eps);
}
