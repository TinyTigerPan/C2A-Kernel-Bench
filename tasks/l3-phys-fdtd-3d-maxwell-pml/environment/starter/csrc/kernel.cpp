#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void fdtd_update_h_kernel(
    GM_ADDR Ex, GM_ADDR Ey, GM_ADDR Ez, GM_ADDR Hx, GM_ADDR Hy, GM_ADDR Hz,
    GM_ADDR da_h, GM_ADDR db_h, GM_ADDR Hx_new, GM_ADDR Hy_new, GM_ADDR Hz_new,
    int32_t NZ, int32_t NY, int32_t NX) {
    // Starter stub
}

extern "C" __global__ __aicore__ void fdtd_update_e_kernel(
    GM_ADDR Ex, GM_ADDR Ey, GM_ADDR Ez, GM_ADDR Hx_new, GM_ADDR Hy_new, GM_ADDR Hz_new,
    GM_ADDR ca_e, GM_ADDR cb_e, GM_ADDR Ex_new, GM_ADDR Ey_new, GM_ADDR Ez_new,
    int32_t NZ, int32_t NY, int32_t NX) {
    // Starter stub
}

void launch_fdtd_3d_maxwell_pml(
    uint32_t blockDim, void* stream,
    void* Ex, void* Ey, void* Ez, void* Hx, void* Hy, void* Hz,
    void* ca_e, void* cb_e, void* da_h, void* db_h,
    void* Ex_new, void* Ey_new, void* Ez_new,
    void* Hx_new, void* Hy_new, void* Hz_new,
    int32_t NZ, int32_t NY, int32_t NX) {
    fdtd_update_h_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(Ex), reinterpret_cast<uint8_t*>(Ey), reinterpret_cast<uint8_t*>(Ez),
        reinterpret_cast<uint8_t*>(Hx), reinterpret_cast<uint8_t*>(Hy), reinterpret_cast<uint8_t*>(Hz),
        reinterpret_cast<uint8_t*>(da_h), reinterpret_cast<uint8_t*>(db_h),
        reinterpret_cast<uint8_t*>(Hx_new), reinterpret_cast<uint8_t*>(Hy_new), reinterpret_cast<uint8_t*>(Hz_new),
        NZ, NY, NX);
    fdtd_update_e_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(Ex), reinterpret_cast<uint8_t*>(Ey), reinterpret_cast<uint8_t*>(Ez),
        reinterpret_cast<uint8_t*>(Hx_new), reinterpret_cast<uint8_t*>(Hy_new), reinterpret_cast<uint8_t*>(Hz_new),
        reinterpret_cast<uint8_t*>(ca_e), reinterpret_cast<uint8_t*>(cb_e),
        reinterpret_cast<uint8_t*>(Ex_new), reinterpret_cast<uint8_t*>(Ey_new), reinterpret_cast<uint8_t*>(Ez_new),
        NZ, NY, NX);
}
