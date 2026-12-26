#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void gsplat_proj_2d_cov_kernel(
    GM_ADDR means, GM_ADDR quats, GM_ADDR scales, GM_ADDR viewmats, GM_ADDR Ks,
    GM_ADDR radii, GM_ADDR means2d, GM_ADDR depths, GM_ADDR conics, GM_ADDR comps,
    int64_t C, int64_t N, int32_t W, int32_t H,
    float eps2d, float near_p, float far_p, float radius_clip) {
    // Starter stub: implement Ascend C 3DGS EWA 3D-to-2D Projection kernel here.
}

void launch_gsplat_proj_2d_cov(
    uint32_t blockDim, void* stream,
    void* means, void* quats, void* scales, void* viewmats, void* Ks,
    void* radii, void* means2d, void* depths, void* conics, void* comps,
    int64_t C, int64_t N, int32_t W, int32_t H,
    float eps2d, float near_p, float far_p, float radius_clip) {
    gsplat_proj_2d_cov_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means), reinterpret_cast<uint8_t*>(quats),
        reinterpret_cast<uint8_t*>(scales), reinterpret_cast<uint8_t*>(viewmats),
        reinterpret_cast<uint8_t*>(Ks), reinterpret_cast<uint8_t*>(radii),
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(depths),
        reinterpret_cast<uint8_t*>(conics), reinterpret_cast<uint8_t*>(comps),
        C, N, W, H, eps2d, near_p, far_p, radius_clip);
}
