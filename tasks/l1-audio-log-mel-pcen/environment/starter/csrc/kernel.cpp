#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void audio_log_mel_pcen_kernel(
    GM_ADDR energy, GM_ADDR smooth_m, GM_ADDR alpha, GM_ADDR delta, GM_ADDR root_r, GM_ADDR out,
    int64_t B, int64_t T, int64_t F, float eps) {
    // Starter stub: implement Ascend C Audio Log-Mel PCEN kernel here.
}

void launch_audio_log_mel_pcen(
    uint32_t blockDim, void* stream,
    void* energy, void* smooth_m, void* alpha, void* delta, void* root_r, void* out,
    int64_t B, int64_t T, int64_t F, float eps) {
    audio_log_mel_pcen_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(energy), reinterpret_cast<uint8_t*>(smooth_m),
        reinterpret_cast<uint8_t*>(alpha), reinterpret_cast<uint8_t*>(delta),
        reinterpret_cast<uint8_t*>(root_r), reinterpret_cast<uint8_t*>(out),
        B, T, F, eps);
}
