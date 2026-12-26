// Reference CUDA block online-softmax step modeled after zhuzilin/ring-flash-attention
// 4-NPU Non-Causal Ring FlashAttention across 4 Sequence Shards
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace ring_flash_attn {

// Ring algorithm across world_size=4 ranks:
//   Initialize O = 0, m = -inf, l = 0
//   For step in 0..3:
//     Launch async send(K_cur, V_cur -> next_rank), recv(K_next, V_next <- prev_rank)
//     Online-softmax update (O, m, l) with (Q_local, K_cur, V_cur, sm_scale)
//     Wait for comm and swap buffers
//   Finalize: O_out = bf16(O / l)

__global__ void ring_attn_step_kernel(
    const __nv_bfloat16* __restrict__ Q,   // [BH, S_q, D]
    const __nv_bfloat16* __restrict__ K,   // [BH, S_k, D]
    const __nv_bfloat16* __restrict__ V,   // [BH, S_k, D]
    float* __restrict__ O,                 // [BH, S_q, D]
    float* __restrict__ M,                 // [BH, S_q]
    float* __restrict__ L,                 // [BH, S_q]
    int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale) {
  int64_t row = blockIdx.x;
  if (row >= BH * S_q) return;
  int64_t bh = row / S_q;

  float m_i = M[row];
  float l_i = L[row];

  for (int64_t kv = 0; kv < S_k; ++kv) {
    float dot = 0.0f;
    for (int64_t d = 0; d < D; ++d) {
      dot += __bfloat162float(Q[row * D + d]) * __bfloat162float(K[(bh * S_k + kv) * D + d]);
    }
    float score = dot * sm_scale;
    float m_new = fmaxf(m_i, score);
    float alpha = (m_i > -1e29f) ? expf(m_i - m_new) : 0.0f;
    float p = expf(score - m_new);
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
      O[row * D + d] = O[row * D + d] * alpha + p * __bfloat162float(V[(bh * S_k + kv) * D + d]);
    }
    l_i = l_i * alpha + p;
    m_i = m_new;
  }
  if (threadIdx.x == 0) {
    M[row] = m_i;
    L[row] = l_i;
  }
}

}  // namespace ring_flash_attn
