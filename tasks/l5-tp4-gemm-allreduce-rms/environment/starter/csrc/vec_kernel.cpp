#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fused_add_rmsnorm_kernel(
    GM_ADDR ar_in, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR norm_out, GM_ADDR upd_res,
    int64_t M, int64_t N, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* ar_in, void* residual, void* gamma,
                              void* norm_out, void* upd_res,
                              int64_t M, int64_t N, float eps) {
    fused_add_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(ar_in), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(gamma), reinterpret_cast<uint8_t*>(norm_out),
        reinterpret_cast<uint8_t*>(upd_res), M, N, eps);
}
