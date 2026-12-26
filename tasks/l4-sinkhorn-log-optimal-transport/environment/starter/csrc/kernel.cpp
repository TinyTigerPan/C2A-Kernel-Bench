#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void sinkhorn_prep_kernel(
    GM_ADDR pts, GM_ADDR log_w, GM_ADDR pts_scaled, GM_ADDR pts_t, GM_ADDR base_bias, GM_ADDR src_bias,
    int64_t B, int64_t N, int64_t D, float eps) {}

extern "C" __global__ __aicore__ void sinkhorn_lse_step_kernel(
    GM_ADDR src_scaled, GM_ADDR src_bias,
    GM_ADDR dst_t, GM_ADDR pot_dst, GM_ADDR dst_base_bias, GM_ADDR pot_src_out,
    int64_t B, int64_t N_src, int64_t N_dst, int64_t D, float eps) {}

void launch_sinkhorn_prep(
    uint32_t blockDim, void* stream,
    void* pts, void* log_w, void* pts_scaled, void* pts_t, void* base_bias, void* src_bias,
    int64_t B, int64_t N, int64_t D, float eps) {
    sinkhorn_prep_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pts), reinterpret_cast<uint8_t*>(log_w),
        reinterpret_cast<uint8_t*>(pts_scaled), reinterpret_cast<uint8_t*>(pts_t),
        reinterpret_cast<uint8_t*>(base_bias), reinterpret_cast<uint8_t*>(src_bias),
        B, N, D, eps);
}

void launch_sinkhorn_lse_step(
    uint32_t blockDim, void* stream,
    void* src_scaled, void* src_bias,
    void* dst_t, void* pot_dst, void* dst_base_bias, void* pot_src_out,
    int64_t B, int64_t N_src, int64_t N_dst, int64_t D, float eps) {
    sinkhorn_lse_step_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(src_scaled), reinterpret_cast<uint8_t*>(src_bias),
        reinterpret_cast<uint8_t*>(dst_t), reinterpret_cast<uint8_t*>(pot_dst),
        reinterpret_cast<uint8_t*>(dst_base_bias), reinterpret_cast<uint8_t*>(pot_src_out),
        B, N_src, N_dst, D, eps);
}
