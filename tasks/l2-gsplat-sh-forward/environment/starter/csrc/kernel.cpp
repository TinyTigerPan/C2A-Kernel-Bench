#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void gsplat_sh_forward_kernel(
    GM_ADDR dirs, GM_ADDR coeffs, GM_ADDR colors, int64_t N) {
    // Starter stub: implement Ascend C 3DGS Degree-3 SH Forward kernel here.
}

void launch_gsplat_sh_forward(
    uint32_t blockDim, void* stream,
    void* dirs, void* coeffs, void* colors, int64_t N) {
    gsplat_sh_forward_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(dirs), reinterpret_cast<uint8_t*>(coeffs),
        reinterpret_cast<uint8_t*>(colors), N);
}
