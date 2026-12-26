#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void moe_weighted_combine_kernel(
    GM_ADDR ret_buf, GM_ADDR inv_order, GM_ADDR topk_weights, GM_ADDR out,
    int64_t M, int64_t K, int64_t H) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_moe_weighted_combine(uint32_t blockDim, void* stream,
                                 void* ret_buf, void* inv_order,
                                 void* topk_weights, void* out,
                                 int64_t M, int64_t K, int64_t H) {
    moe_weighted_combine_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(ret_buf), reinterpret_cast<uint8_t*>(inv_order),
        reinterpret_cast<uint8_t*>(topk_weights), reinterpret_cast<uint8_t*>(out),
        M, K, H);
}
