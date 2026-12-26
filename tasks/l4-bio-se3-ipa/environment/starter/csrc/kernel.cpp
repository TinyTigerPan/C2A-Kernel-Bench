#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void se3_ipa_kernel(
    GM_ADDR R, GM_ADDR t, GM_ADDR q_s, GM_ADDR k_s, GM_ADDR v_s,
    GM_ADDR q_p, GM_ADDR k_p, GM_ADDR v_p, GM_ADDR pair_bias, GM_ADDR gamma,
    GM_ADDR out_s, GM_ADDR out_p, GM_ADDR out_p_norm,
    int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L) {
    // Starter stub: implement Ascend C SE(3) Invariant Point Attention kernel here.
}

void launch_se3_ipa(
    uint32_t blockDim, void* stream,
    void* R, void* t, void* q_s, void* k_s, void* v_s,
    void* q_p, void* k_p, void* v_p, void* pair_bias, void* gamma,
    void* out_s, void* out_p, void* out_p_norm,
    int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L) {
    se3_ipa_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(R), reinterpret_cast<uint8_t*>(t),
        reinterpret_cast<uint8_t*>(q_s), reinterpret_cast<uint8_t*>(k_s),
        reinterpret_cast<uint8_t*>(v_s), reinterpret_cast<uint8_t*>(q_p),
        reinterpret_cast<uint8_t*>(k_p), reinterpret_cast<uint8_t*>(v_p),
        reinterpret_cast<uint8_t*>(pair_bias), reinterpret_cast<uint8_t*>(gamma),
        reinterpret_cast<uint8_t*>(out_s), reinterpret_cast<uint8_t*>(out_p),
        reinterpret_cast<uint8_t*>(out_p_norm), B, H, N, C, P_qk, P_v, w_L);
}
