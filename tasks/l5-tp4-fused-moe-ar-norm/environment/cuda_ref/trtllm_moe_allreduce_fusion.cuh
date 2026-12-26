// Reference CUDA pattern: FlashInfer / TensorRT-LLM Fused MoE Top-K Reduce + TP AllReduce + Residual Add + RMSNorm
// Inspired by flashinfer-ai/flashinfer (include/flashinfer/comm/trtllm_moe_allreduce_fusion.cuh)
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void moe_topk_reduce_bf16_cuda(
    const __nv_bfloat16* __restrict__ expert_partial,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ local_sum,
    int64_t M, int64_t K, int64_t H) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            acc += topk_weights[m * K + k] * __bfloat162float(expert_partial[(m * K + k) * H + h]);
        }
        local_sum[m * H + h] = __float2bfloat16(acc);
    }
}

__global__ void fused_add_rmsnorm_bf16_cuda(
    const __nv_bfloat16* __restrict__ ar_in,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* __restrict__ upd_res,
    int64_t M, int64_t H, float eps) {
    extern __shared__ float smem[];
    int64_t m = blockIdx.x;
    if (m >= M) return;
    float sq = 0.0f;
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        float v = __bfloat162float(ar_in[m * H + h]) + __bfloat162float(residual[m * H + h]);
        upd_res[m * H + h] = __float2bfloat16(v);
        sq += v * v;
    }
    smem[threadIdx.x] = sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float rstd = rsqrtf(smem[0] / (float)H + eps);
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        float v = __bfloat162float(ar_in[m * H + h]) + __bfloat162float(residual[m * H + h]);
        norm_out[m * H + h] = __float2bfloat16(v * rstd * __bfloat162float(gamma[h]));
    }
}
