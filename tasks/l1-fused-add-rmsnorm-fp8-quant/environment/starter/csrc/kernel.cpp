#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fused_add_rmsnorm_int8_quant_kernel(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR q_out, GM_ADDR scale_out, GM_ADDR x_res_out,
    int64_t M, int64_t H, float eps) {
    // Starter stub: implement Ascend C Fused Add + RMSNorm + Dynamic INT8 Quant kernel here.
}

void launch_fused_add_rmsnorm_int8_quant(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* weight,
    void* q_out, void* scale_out, void* x_res_out,
    int64_t M, int64_t H, float eps) {
    fused_add_rmsnorm_int8_quant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(weight), reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(scale_out), reinterpret_cast<uint8_t*>(x_res_out),
        M, H, eps);
}
