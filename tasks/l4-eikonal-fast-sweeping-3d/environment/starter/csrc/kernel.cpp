#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void eikonal_redblack_half_kernel(
    GM_ADDR T_in, GM_ADDR T_out, GM_ADDR slowness,
    int32_t NZ, int32_t NY, int32_t NX, int32_t color) {
    // Starter stub: implement Ascend C 3D Eikonal Red-Black Godunov Upwind half-sweep here.
}

void launch_eikonal_redblack_half(
    uint32_t blockDim, void* stream,
    void* T_in, void* T_out, void* slowness,
    int32_t NZ, int32_t NY, int32_t NX, int32_t color) {
    eikonal_redblack_half_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(T_in), reinterpret_cast<uint8_t*>(T_out),
        reinterpret_cast<uint8_t*>(slowness), NZ, NY, NX, color);
}
