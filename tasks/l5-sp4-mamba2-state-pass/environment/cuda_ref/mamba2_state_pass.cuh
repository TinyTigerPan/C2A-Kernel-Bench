// Reference CUDA pattern: Sequence-Parallel Mamba-2 SSM State Passing & Local Boundary Correction
// Inspired by state-spaces/mamba (mamba_ssm/ops/triton/ssd_state_passing.py)
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void mamba2_state_prefix_cuda(
    const float* __restrict__ all_states,  // [W, BH, P*N]
    const float* __restrict__ all_decays,  // [W, BH]
    float* __restrict__ h_init_out,        // [BH, P*N]
    float* __restrict__ final_state_out,   // [BH, P*N]
    int64_t W, int64_t BH, int64_t PN, int64_t rank) {
    int64_t bh = blockIdx.x;
    if (bh >= BH) return;
    for (int64_t i = threadIdx.x; i < PN; i += blockDim.x) {
        float acc = 0.0f;
        for (int64_t r = 0; r < rank; ++r) {
            float d = all_decays[r * BH + bh];
            acc = d * acc + all_states[(r * BH + bh) * PN + i];
        }
        h_init_out[bh * PN + i] = acc;
        float dr = all_decays[rank * BH + bh];
        final_state_out[bh * PN + i] = dr * acc + all_states[(rank * BH + bh) * PN + i];
    }
}

__global__ void mamba2_boundary_correct_cuda(
    const float* __restrict__ y_local,     // [B, S, H, P]
    const float* __restrict__ C_local,     // [B, S, H, N]
    const float* __restrict__ dA_cumsum,   // [B, S, H]
    const float* __restrict__ h_init,      // [B, H, P, N]
    float* __restrict__ y_global,          // [B, S, H, P]
    int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = B * S * H * P;
    if (idx >= total) return;
    int64_t p = idx % P;
    int64_t t1 = idx / P;
    int64_t h = t1 % H;
    int64_t t2 = t1 / H;
    int64_t s = t2 % S;
    int64_t b = t2 / S;
    float dot = 0.0f;
    const float* hp = h_init + (((b * H + h) * P + p) * N_st);
    const float* cp = C_local + (((b * S + s) * H + h) * N_st);
    for (int64_t n = 0; n < N_st; ++n) dot += hp[n] * cp[n];
    float scale = expf(dA_cumsum[(b * S + s) * H + h]);
    y_global[idx] = y_local[idx] + scale * dot;
}
