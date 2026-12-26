#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void sgm_8dir_pass_kernel(
    GM_ADDR cost_vol, GM_ADDR agg_cost,
    int32_t H, int32_t W, int32_t D, float p1, float p2, int32_t pass_id) {
    // Starter stub: implement Ascend C 8-direction SGM scanline DP here.
}

void launch_sgm_8dir_stereo_cost_dp(
    uint32_t blockDim, void* stream,
    void* cost_vol, void* agg_cost,
    int32_t H, int32_t W, int32_t D, float p1, float p2) {
    for (int32_t pass_id = 0; pass_id < 4; ++pass_id) {
        sgm_8dir_pass_kernel<<<blockDim, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(cost_vol), reinterpret_cast<uint8_t*>(agg_cost),
            H, W, D, p1, p2, pass_id);
    }
}
