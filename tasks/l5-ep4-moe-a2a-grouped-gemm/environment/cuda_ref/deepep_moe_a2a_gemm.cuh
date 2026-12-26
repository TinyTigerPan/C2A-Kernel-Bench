// Reference CUDA pattern: DeepEP intranode All-to-All Dispatch + Grouped Expert Gate/Up SwiGLU + Weighted Combine
// Inspired by deepseek-ai/DeepEP (csrc/kernels/intranode.cu) and vllm-project/vllm (csrc/moe/moe_permute_unpermute_op.cu)
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void moe_gather_pack_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ src_tok_idx,
    __nv_bfloat16* __restrict__ send_buf,
    int64_t num_tokens, int64_t H) {
    int64_t row = blockIdx.x;
    if (row >= num_tokens) return;
    int64_t src = src_tok_idx[row];
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        send_buf[row * H + h] = x[src * H + h];
    }
}

__global__ void fused_swiglu_bf16_cuda(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t total_elems) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    float sg = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(sg * u);
}

__global__ void moe_weighted_combine_cuda(
    const __nv_bfloat16* __restrict__ ret_buf,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int64_t M, int64_t K, int64_t H) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            int64_t pos = inv_order[m * K + k];
            acc += topk_weights[m * K + k] * __bfloat162float(ret_buf[pos * H + h]);
        }
        out[m * H + h] = __float2bfloat16(acc);
    }
}
