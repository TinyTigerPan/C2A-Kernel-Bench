#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void hy_v4_ihc_superfused_kernel(
    GM_ADDR residual_in, GM_ADDR x, GM_ADDR post_in,
    GM_ADDR weight, GM_ADDR hc_scale, GM_ADDR hc_base, GM_ADDR norm_weight,
    GM_ADDR hidden_out, GM_ADDR post_out, GM_ADDR residual_out,
    int64_t M, int64_t H, int32_t has_post,
    float magnitude, float hc_eps, float rms_eps, float var_eps) {
    // Starter stub: implement Ascend C Hunyuan-V4 iHC Superfused kernel here.
}

void launch_hy_v4_ihc_superfused(
    uint32_t blockDim, void* stream,
    void* residual_in, void* x, void* post_in,
    void* weight, void* hc_scale, void* hc_base, void* norm_weight,
    void* hidden_out, void* post_out, void* residual_out,
    int64_t M, int64_t H, int32_t has_post,
    float magnitude, float hc_eps, float rms_eps, float var_eps) {
    hy_v4_ihc_superfused_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual_in), reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(post_in), reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(hc_scale), reinterpret_cast<uint8_t*>(hc_base),
        reinterpret_cast<uint8_t*>(norm_weight), reinterpret_cast<uint8_t*>(hidden_out),
        reinterpret_cast<uint8_t*>(post_out), reinterpret_cast<uint8_t*>(residual_out),
        M, H, has_post, magnitude, hc_eps, rms_eps, var_eps);
}
