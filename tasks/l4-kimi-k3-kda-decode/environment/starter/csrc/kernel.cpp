#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void kimi_k3_kda_decode_kernel(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR conv_state,
    GM_ADDR raw_g, GM_ADDR raw_beta, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR state_indices, GM_ADDR state, GM_ADDR out,
    GM_ADDR output_gate, GM_ADDR norm_weight,
    int64_t B, int64_t H, int64_t slots,
    int32_t has_bias, int32_t has_lb, int32_t has_onorm,
    float lower_bound, float norm_eps) {
    // Starter stub: implement Ascend C Kimi-K3 Fused KDA Decode kernel here.
}

void launch_kimi_k3_kda_decode(
    uint32_t blockDim, void* stream,
    void* x, void* weight, void* bias, void* conv_state,
    void* raw_g, void* raw_beta, void* a_log, void* dt_bias,
    void* state_indices, void* state, void* out,
    void* output_gate, void* norm_weight,
    int64_t B, int64_t H, int64_t slots,
    int32_t has_bias, int32_t has_lb, int32_t has_onorm,
    float lower_bound, float norm_eps) {
    kimi_k3_kda_decode_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(bias), reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<uint8_t*>(raw_g), reinterpret_cast<uint8_t*>(raw_beta),
        reinterpret_cast<uint8_t*>(a_log), reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(state_indices), reinterpret_cast<uint8_t*>(state),
        reinterpret_cast<uint8_t*>(out), reinterpret_cast<uint8_t*>(output_gate),
        reinterpret_cast<uint8_t*>(norm_weight),
        B, H, slots, has_bias, has_lb, has_onorm, lower_bound, norm_eps);
}
