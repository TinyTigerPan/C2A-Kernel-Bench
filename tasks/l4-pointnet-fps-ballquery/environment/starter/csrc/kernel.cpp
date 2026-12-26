#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void pointnet_fps_kernel(
    GM_ADDR xyz, GM_ADDR centroids, int32_t B, int32_t N, int32_t M) {
    // Starter stub: implement Ascend C FPS kernel here.
}

extern "C" __global__ __aicore__ void pointnet_ballquery_kernel(
    GM_ADDR xyz, GM_ADDR centroids, GM_ADDR ball_idx,
    int32_t B, int32_t N, int32_t M, float radius2, int32_t max_nbr) {
    // Starter stub: implement Ascend C BallQuery kernel here.
}

void launch_pointnet_fps_ballquery(
    uint32_t fpsBlockDim, uint32_t bqBlockDim, void* stream,
    void* xyz, void* centroids, void* ball_idx,
    int32_t B, int32_t N, int32_t M, float radius2, int32_t max_nbr) {
    pointnet_fps_kernel<<<fpsBlockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(xyz), reinterpret_cast<uint8_t*>(centroids), B, N, M);
    pointnet_ballquery_kernel<<<bqBlockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(xyz), reinterpret_cast<uint8_t*>(centroids),
        reinterpret_cast<uint8_t*>(ball_idx), B, N, M, radius2, max_nbr);
}
