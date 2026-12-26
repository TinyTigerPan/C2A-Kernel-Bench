#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fused_add_rmsnorm_kernel(
    GM_ADDR rs_in, GM_ADDR res_shard, GM_ADDR gamma,
    GM_ADDR norm_shard, GM_ADDR upd_res_shard,
    int64_t M_shard, int64_t N, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* rs_in, void* res_shard, void* gamma,
                              void* norm_shard, void* upd_res_shard,
                              int64_t M_shard, int64_t N, float eps) {
    fused_add_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(rs_in), reinterpret_cast<uint8_t*>(res_shard),
        reinterpret_cast<uint8_t*>(gamma), reinterpret_cast<uint8_t*>(norm_shard),
        reinterpret_cast<uint8_t*>(upd_res_shard), M_shard, N, eps);
}
