#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void grad_sqsum_nonfinite_part1_kernel(
    GM_ADDR grad_shard, GM_ADDR partial_sq, GM_ADDR partial_inf, int64_t N_shard) {
    // Starter stub
}

extern "C" __global__ __aicore__ void grad_sqsum_finalize_kernel(
    GM_ADDR partial_sq, GM_ADDR partial_inf,
    GM_ADDR local_sq_sum, GM_ADDR local_found_inf, int32_t num_blocks) {
    // Starter stub
}

extern "C" __global__ __aicore__ void grad_clip_scale_kernel(
    GM_ADDR grad_shard, GM_ADDR global_sq_sum, GM_ADDR global_found_inf,
    GM_ADDR grad_clipped, GM_ADDR global_norm_out, GM_ADDR found_inf_out,
    int64_t N_shard, float max_norm, float eps) {
    // Starter stub
}

void launch_grad_sqsum_nonfinite(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* partial_sq, void* partial_inf, int64_t N_shard) {
    grad_sqsum_nonfinite_part1_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_shard),
        reinterpret_cast<uint8_t*>(partial_sq),
        reinterpret_cast<uint8_t*>(partial_inf),
        N_shard);
}

void launch_grad_sqsum_finalize(
    void* stream,
    void* partial_sq, void* partial_inf,
    void* local_sq_sum, void* local_found_inf, int32_t num_blocks) {
    grad_sqsum_finalize_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(partial_sq),
        reinterpret_cast<uint8_t*>(partial_inf),
        reinterpret_cast<uint8_t*>(local_sq_sum),
        reinterpret_cast<uint8_t*>(local_found_inf),
        num_blocks);
}

void launch_grad_clip_scale(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* global_sq_sum, void* global_found_inf,
    void* grad_clipped, void* global_norm_out, void* found_inf_out,
    int64_t N_shard, float max_norm, float eps) {
    grad_clip_scale_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_shard),
        reinterpret_cast<uint8_t*>(global_sq_sum),
        reinterpret_cast<uint8_t*>(global_found_inf),
        reinterpret_cast<uint8_t*>(grad_clipped),
        reinterpret_cast<uint8_t*>(global_norm_out),
        reinterpret_cast<uint8_t*>(found_inf_out),
        N_shard, max_norm, eps);
}
