#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void pme_bspline_spread_kernel(
    GM_ADDR coords, GM_ADDR charges, GM_ADDR grid,
    int32_t M, int32_t Ng) {
    // Starter stub: implement Ascend C PME B-spline order-4 charge spreading kernel here.
}

void launch_pme_bspline_spread(
    uint32_t blockDim, void* stream,
    void* coords, void* charges, void* grid,
    int32_t M, int32_t Ng) {
    pme_bspline_spread_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(coords), reinterpret_cast<uint8_t*>(charges),
        reinterpret_cast<uint8_t*>(grid), M, Ng);
}
