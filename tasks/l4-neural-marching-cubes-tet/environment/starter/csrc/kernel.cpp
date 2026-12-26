#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void marching_tetrahedra_kernel(
    GM_ADDR verts, GM_ADDR sdf, GM_ADDR tets,
    GM_ADDR tri_verts, GM_ADDR tri_counts,
    int64_t V, int64_t T) {
    // Starter stub: implement Ascend C Marching Tetrahedra kernel here.
}

void launch_marching_tetrahedra(
    uint32_t blockDim, void* stream,
    void* verts, void* sdf, void* tets,
    void* tri_verts, void* tri_counts,
    int64_t V, int64_t T) {
    marching_tetrahedra_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(verts), reinterpret_cast<uint8_t*>(sdf),
        reinterpret_cast<uint8_t*>(tets), reinterpret_cast<uint8_t*>(tri_verts),
        reinterpret_cast<uint8_t*>(tri_counts), V, T);
}
