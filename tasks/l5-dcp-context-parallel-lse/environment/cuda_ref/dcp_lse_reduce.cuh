// Reference CUDA kernel modeled after flashinfer-ai/flashinfer
// include/flashinfer/comm/dcp_lse_reduce.cuh
// Distributed Context-Parallel (CP=4) FlashAttention Output & Log-Sum-Exp Merge
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace flashinfer {
namespace comm {

template <int WORLD_SIZE, int HEAD_DIM>
__global__ void dcp_lse_merge_kernel(
    const __nv_bfloat16* __restrict__ all_out,  // [WORLD_SIZE, N_rows, HEAD_DIM]
    const float* __restrict__ all_lse,          // [WORLD_SIZE, N_rows]
    __nv_bfloat16* __restrict__ merged_out,     // [N_rows, HEAD_DIM]
    float* __restrict__ merged_lse,             // [N_rows]
    int64_t N_rows) {
  int64_t row = blockIdx.x;
  if (row >= N_rows) return;

  float lse_vals[WORLD_SIZE];
  float max_lse = -INFINITY;
  bool any_valid = false;
  #pragma unroll
  for (int r = 0; r < WORLD_SIZE; ++r) {
    float v = all_lse[r * N_rows + row];
    lse_vals[r] = v;
    if (v > -1e30f) {
      if (!any_valid || v > max_lse) max_lse = v;
      any_valid = true;
    }
  }

  float weights[WORLD_SIZE];
  float sum_w = 0.0f;
  if (any_valid) {
    #pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      float w = (lse_vals[r] > -1e30f) ? expf(lse_vals[r] - max_lse) : 0.0f;
      weights[r] = w;
      sum_w += w;
    }
    float inv_sum = 1.0f / sum_w;
    #pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) weights[r] *= inv_sum;
    if (threadIdx.x == 0) merged_lse[row] = max_lse + logf(sum_w);
  } else {
    #pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) weights[r] = 0.0f;
    if (threadIdx.x == 0) merged_lse[row] = -INFINITY;
  }

  for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
    float acc = 0.0f;
    if (any_valid) {
      #pragma unroll
      for (int r = 0; r < WORLD_SIZE; ++r) {
        if (weights[r] != 0.0f) {
          acc += weights[r] * __bfloat162float(all_out[(r * N_rows + row) * HEAD_DIM + d]);
        }
      }
    }
    merged_out[row * HEAD_DIM + d] = __float2bfloat16(acc);
  }
}

}  // namespace comm
}  // namespace flashinfer
