#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void natten_3d_spatiotemporal_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rpb, GM_ADDR out,
    int32_t B, int32_t T, int32_t H, int32_t W, int32_t Heads, int32_t D,
    int32_t kt, int32_t kh, int32_t kw, float sm_scale) {
    // Starter stub: implement Ascend C 3D Spatio-Temporal Neighborhood Attention kernel here.
}

void launch_natten_3d_spatiotemporal_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* rpb, void* out,
    int32_t B, int32_t T, int32_t H, int32_t W, int32_t Heads, int32_t D,
    int32_t kt, int32_t kh, int32_t kw, float sm_scale) {
    natten_3d_spatiotemporal_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v), reinterpret_cast<uint8_t*>(rpb),
        reinterpret_cast<uint8_t*>(out), B, T, H, W, Heads, D, kt, kh, kw, sm_scale);
}
