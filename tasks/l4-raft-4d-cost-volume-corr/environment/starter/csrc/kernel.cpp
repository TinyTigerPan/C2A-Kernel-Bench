#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void raft_4d_cost_volume_corr_kernel(
    GM_ADDR fmap1, GM_ADDR f2_0, GM_ADDR f2_1, GM_ADDR f2_2, GM_ADDR f2_3,
    GM_ADDR coords, GM_ADDR corr,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t radius, float inv_sqrt_c) {
    // Starter stub: implement Ascend C RAFT 4D pyramid correlation kernel here.
}

void launch_raft_4d_cost_volume_corr(
    uint32_t blockDim, void* stream,
    void* fmap1, void* f2_0, void* f2_1, void* f2_2, void* f2_3,
    void* coords, void* corr,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t radius, float inv_sqrt_c) {
    raft_4d_cost_volume_corr_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(fmap1),
        reinterpret_cast<uint8_t*>(f2_0), reinterpret_cast<uint8_t*>(f2_1),
        reinterpret_cast<uint8_t*>(f2_2), reinterpret_cast<uint8_t*>(f2_3),
        reinterpret_cast<uint8_t*>(coords), reinterpret_cast<uint8_t*>(corr),
        B, H, W, C, radius, inv_sqrt_c);
}
