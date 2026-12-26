#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void sar_backprojection_kernel(
    GM_ADDR pulses_re, GM_ADDR pulses_im, GM_ADDR plat_pos,
    GM_ADDR img_x, GM_ADDR img_y, GM_ADDR img_re, GM_ADDR img_im,
    int32_t N_pixels, int32_t N_pulses, int32_t N_range,
    float r0, float inv_dr, float k_phase) {}

void launch_sar_backprojection(
    uint32_t blockDim, void* stream,
    void* pulses_re, void* pulses_im, void* plat_pos,
    void* img_x, void* img_y, void* img_re, void* img_im,
    int32_t N_pixels, int32_t N_pulses, int32_t N_range,
    float r0, float inv_dr, float k_phase) {
    sar_backprojection_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pulses_re), reinterpret_cast<uint8_t*>(pulses_im),
        reinterpret_cast<uint8_t*>(plat_pos), reinterpret_cast<uint8_t*>(img_x),
        reinterpret_cast<uint8_t*>(img_y), reinterpret_cast<uint8_t*>(img_re),
        reinterpret_cast<uint8_t*>(img_im), N_pixels, N_pulses, N_range, r0, inv_dr, k_phase);
}
