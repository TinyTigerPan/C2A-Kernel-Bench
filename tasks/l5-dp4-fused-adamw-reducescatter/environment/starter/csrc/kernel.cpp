#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void adamw_shard_kernel(
    GM_ADDR grad_shard, GM_ADDR param_in, GM_ADDR m_in, GM_ADDR v_in,
    GM_ADDR param_bf16_out, GM_ADDR param_out, GM_ADDR m_out, GM_ADDR v_out,
    int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
    float beta2, float one_minus_beta2, float decay_factor,
    float step_size, float inv_sqrt_bc2, float eps) {
    // Starter stub
}

void launch_adamw_shard(uint32_t blockDim, void* stream,
                        void* grad_shard, void* param_in, void* m_in, void* v_in,
                        void* param_bf16_out, void* param_out, void* m_out, void* v_out,
                        int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
                        float beta2, float one_minus_beta2, float decay_factor,
                        float step_size, float inv_sqrt_bc2, float eps) {
    adamw_shard_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_shard), reinterpret_cast<uint8_t*>(param_in),
        reinterpret_cast<uint8_t*>(m_in), reinterpret_cast<uint8_t*>(v_in),
        reinterpret_cast<uint8_t*>(param_bf16_out), reinterpret_cast<uint8_t*>(param_out),
        reinterpret_cast<uint8_t*>(m_out), reinterpret_cast<uint8_t*>(v_out),
        N_shard, inv_world, beta1, one_minus_beta1, beta2, one_minus_beta2,
        decay_factor, step_size, inv_sqrt_bc2, eps);
}
