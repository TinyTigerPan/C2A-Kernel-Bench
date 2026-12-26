#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void moe_topk_reduce_kernel(
    GM_ADDR expert_partial, GM_ADDR topk_weights, GM_ADDR local_sum,
    int64_t M, int64_t K, int64_t H) {
    // Starter stub
}

extern "C" __global__ __aicore__ void fused_add_rmsnorm_kernel(
    GM_ADDR ar_in, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR norm_out, GM_ADDR upd_res,
    int64_t M, int64_t H, float eps) {
    // Starter stub
}

void launch_moe_topk_reduce(uint32_t blockDim, void* stream,
                            void* expert_partial, void* topk_weights, void* local_sum,
                            int64_t M, int64_t K, int64_t H) {
    moe_topk_reduce_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(expert_partial), reinterpret_cast<uint8_t*>(topk_weights),
        reinterpret_cast<uint8_t*>(local_sum), M, K, H);
}

void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* ar_in, void* residual, void* gamma,
                              void* norm_out, void* upd_res,
                              int64_t M, int64_t H, float eps) {
    fused_add_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(ar_in), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(gamma), reinterpret_cast<uint8_t*>(norm_out),
        reinterpret_cast<uint8_t*>(upd_res), M, H, eps);
}
