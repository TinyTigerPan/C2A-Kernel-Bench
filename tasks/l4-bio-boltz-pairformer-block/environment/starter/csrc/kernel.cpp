#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void boltz_pairformer_block_kernel(
    GM_ADDR z,
    GM_ADDR out_ap, GM_ADDR out_ag, GM_ADDR out_bp, GM_ADDR out_bg, GM_ADDR out_g,
    GM_ADDR in_ap,  GM_ADDR in_ag,  GM_ADDR in_bp,  GM_ADDR in_bg,  GM_ADDR in_g,
    GM_ADDR ln_out_w, GM_ADDR ln_out_b,
    GM_ADDR ln_in_w,  GM_ADDR ln_in_b,
    GM_ADDR ln_tr_w,  GM_ADDR ln_tr_b,
    GM_ADDR w_gate, GM_ADDR w_up, GM_ADDR w_down,
    GM_ADDR z_out,
    int64_t B, int64_t N, int64_t C, int64_t H, float eps) {
    // Starter stub: implement Ascend C super-fused Pairformer Pair Block here.
}

void launch_boltz_pairformer_block(
    uint32_t blockDim, void* stream,
    void* z,
    void* out_ap, void* out_ag, void* out_bp, void* out_bg, void* out_g,
    void* in_ap,  void* in_ag,  void* in_bp,  void* in_bg,  void* in_g,
    void* ln_out_w, void* ln_out_b,
    void* ln_in_w,  void* ln_in_b,
    void* ln_tr_w,  void* ln_tr_b,
    void* w_gate, void* w_up, void* w_down,
    void* z_out,
    int64_t B, int64_t N, int64_t C, int64_t H, float eps) {
    boltz_pairformer_block_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(out_ap), reinterpret_cast<uint8_t*>(out_ag),
        reinterpret_cast<uint8_t*>(out_bp), reinterpret_cast<uint8_t*>(out_bg), reinterpret_cast<uint8_t*>(out_g),
        reinterpret_cast<uint8_t*>(in_ap),  reinterpret_cast<uint8_t*>(in_ag),
        reinterpret_cast<uint8_t*>(in_bp),  reinterpret_cast<uint8_t*>(in_bg),  reinterpret_cast<uint8_t*>(in_g),
        reinterpret_cast<uint8_t*>(ln_out_w), reinterpret_cast<uint8_t*>(ln_out_b),
        reinterpret_cast<uint8_t*>(ln_in_w),  reinterpret_cast<uint8_t*>(ln_in_b),
        reinterpret_cast<uint8_t*>(ln_tr_w),  reinterpret_cast<uint8_t*>(ln_tr_b),
        reinterpret_cast<uint8_t*>(w_gate), reinterpret_cast<uint8_t*>(w_up), reinterpret_cast<uint8_t*>(w_down),
        reinterpret_cast<uint8_t*>(z_out), B, N, C, H, eps);
}
