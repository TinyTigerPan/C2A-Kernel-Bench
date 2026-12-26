#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void cryoem_fourier_slice_insert_kernel(
    GM_ADDR vol_re, GM_ADDR vol_im, GM_ADDR rot_mats, GM_ADDR ctf,
    GM_ADDR slice_re, GM_ADDR slice_im,
    int32_t B, int32_t D, int32_t S, float kb_alpha) {
    // Starter stub: implement Ascend C 3x3x3 Kaiser-Bessel Fourier Slice Extraction here.
}

void launch_cryoem_fourier_slice_insert(
    uint32_t blockDim, void* stream,
    void* vol_re, void* vol_im, void* rot_mats, void* ctf,
    void* slice_re, void* slice_im,
    int32_t B, int32_t D, int32_t S, float kb_alpha) {
    cryoem_fourier_slice_insert_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(vol_re), reinterpret_cast<uint8_t*>(vol_im),
        reinterpret_cast<uint8_t*>(rot_mats), reinterpret_cast<uint8_t*>(ctf),
        reinterpret_cast<uint8_t*>(slice_re), reinterpret_cast<uint8_t*>(slice_im),
        B, D, S, kb_alpha);
}
