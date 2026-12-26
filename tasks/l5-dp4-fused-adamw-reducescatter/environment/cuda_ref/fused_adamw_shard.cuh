// Reference CUDA pattern: FSDP/ZeRO-2 Gradient ReduceScatter + Fused FP32 Master-Weight Decoupled AdamW + BF16 Param AllGather
// Inspired by pytorch/pytorch (aten/src/ATen/native/cuda/FusedAdamWKernel.cu)
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void adamw_shard_fp32_master_cuda(
    const __nv_bfloat16* __restrict__ grad_shard,
    const float* __restrict__ param_in,
    const float* __restrict__ m_in,
    const float* __restrict__ v_in,
    __nv_bfloat16* __restrict__ param_bf16_out,
    float* __restrict__ param_out,
    float* __restrict__ m_out,
    float* __restrict__ v_out,
    int64_t N_shard, float inv_world, float beta1, float beta2,
    float decay_factor, float step_size, float inv_sqrt_bc2, float eps) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_shard) return;
    float g = __bfloat162float(grad_shard[idx]) * inv_world;
    float m = beta1 * m_in[idx] + (1.0f - beta1) * g;
    float v = beta2 * v_in[idx] + (1.0f - beta2) * g * g;
    float p = param_in[idx] * decay_factor - step_size * (m / (sqrtf(v) * inv_sqrt_bc2 + eps));
    m_out[idx] = m;
    v_out[idx] = v;
    param_out[idx] = p;
    param_bf16_out[idx] = __float2bfloat16(p);
}
