#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fmm_m2l_translation_kernel(
    GM_ADDR M_re, GM_ADDR M_im, GM_ADDR interact_src, GM_ADDR interact_type,
    GM_ADDR T_re, GM_ADDR T_im, GM_ADDR L_re, GM_ADDR L_im,
    int64_t N_src, int64_t N_tgt, int32_t K, int64_t T_ops) {
    // Starter stub - implement vectorized complex M2L translation in Ascend C
}

void launch_fmm_m2l_translation(
    uint32_t blockDim, void* stream,
    void* M_re, void* M_im, void* interact_src, void* interact_type,
    void* T_re, void* T_im, void* L_re, void* L_im,
    int64_t N_src, int64_t N_tgt, int32_t K, int64_t T_ops) {
    fmm_m2l_translation_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(M_re), reinterpret_cast<uint8_t*>(M_im),
        reinterpret_cast<uint8_t*>(interact_src), reinterpret_cast<uint8_t*>(interact_type),
        reinterpret_cast<uint8_t*>(T_re), reinterpret_cast<uint8_t*>(T_im),
        reinterpret_cast<uint8_t*>(L_re), reinterpret_cast<uint8_t*>(L_im),
        N_src, N_tgt, K, T_ops);
}
