#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void dcp_lse_merge_kernel(
    GM_ADDR all_out, GM_ADDR all_lse,
    GM_ADDR merged_out, GM_ADDR merged_lse,
    int64_t world, int64_t N_rows, int64_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_dcp_lse_merge(uint32_t blockDim, void* stream,
                          void* all_out, void* all_lse,
                          void* merged_out, void* merged_lse,
                          int64_t world, int64_t N_rows, int64_t D) {
    dcp_lse_merge_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(all_out), reinterpret_cast<uint8_t*>(all_lse),
        reinterpret_cast<uint8_t*>(merged_out), reinterpret_cast<uint8_t*>(merged_lse),
        world, N_rows, D);
}
