#include <cuda_runtime.h>
#include <stdint.h>

// O(3)-Equivariant Channelwise Clebsch-Gordan Tensor Product (l_max = 2: 0e + 1o + 2e = 9 irreps)
// Fused with deterministic CSR edge-to-node aggregation (zero atomics!)
// Matches OpenEquivariance (loop_unroll_conv_det.cuh) / cuEquivariance / e3nn / MACE
__constant__ int8_t CG_I1[83] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 1, 2, 3, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 6, 7, 8, 4, 4, 5, 5, 6, 6, 6, 7, 7, 8, 8, 4, 5, 6, 7, 8, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8};
__constant__ int8_t CG_I2[83] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 1, 2, 3, 1, 1, 2, 3, 1, 2, 3, 1, 2, 3, 3, 4, 5, 6, 8, 5, 6, 7, 4, 6, 7, 8, 0, 0, 0, 0, 0, 1, 3, 1, 2, 1, 2, 3, 2, 3, 1, 3, 4, 5, 6, 7, 8, 4, 5, 6, 7, 4, 5, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 7, 8, 5, 6, 7, 8};
__constant__ int8_t CG_I3[83] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 0, 0, 0, 6, 8, 5, 4, 5, 6, 7, 4, 7, 6, 8, 3, 2, 1, 1, 1, 2, 3, 1, 3, 2, 3, 4, 5, 6, 7, 8, 3, 1, 2, 1, 1, 2, 3, 3, 2, 1, 3, 0, 0, 0, 0, 0, 6, 7, 4, 5, 7, 6, 8, 5, 4, 5, 4, 5, 6, 7, 8, 5, 4, 7, 6, 8, 7, 5, 8, 7, 6};
__constant__ int8_t CG_P[83]  = {0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
__constant__ float  CG_V[83]  = {1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, -0.577350269f, -0.577350269f, -0.577350269f, -0.408248290f, -0.707106781f, 0.707106781f, 0.707106781f, 0.707106781f, 0.816496581f, 0.707106781f, 0.707106781f, 0.707106781f, -0.408248290f, 0.707106781f, -0.547722558f, -0.547722558f, 0.316227766f, 0.547722558f, -0.547722558f, -0.632455532f, -0.547722558f, -0.547722558f, 0.316227766f, -0.547722558f, -0.547722558f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, 1.000000000f, -0.547722558f, -0.547722558f, -0.547722558f, -0.547722558f, 0.316227766f, -0.632455532f, 0.316227766f, -0.547722558f, -0.547722558f, 0.547722558f, -0.547722558f, 0.447213595f, 0.447213595f, 0.447213595f, 0.447213595f, 0.447213595f, 0.534522484f, -0.462910050f, 0.534522484f, -0.462910050f, -0.462910050f, -0.267261242f, 0.462910050f, -0.267261242f, -0.462910050f, 0.462910050f, 0.534522484f, -0.267261242f, -0.534522484f, -0.267261242f, 0.534522484f, -0.462910050f, -0.462910050f, -0.267261242f, -0.267261242f, -0.462910050f, -0.462910050f, 0.462910050f, 0.534522484f, -0.462910050f, 0.534522484f};

__global__ void equivariant_cg_tp_kernel(
    const float* __restrict__ x,       // [N_nodes, C, 9]
    const float* __restrict__ sh,      // [E, 9]
    const float* __restrict__ w,       // [E, C, 11]
    const int32_t* __restrict__ src_idx,// [E]
    const int32_t* __restrict__ row_ptr,// [N_nodes + 1]
    float* __restrict__ out,           // [N_nodes, C, 9]
    int64_t N_nodes, int64_t C
) {
    // One block per dst node, thread c handles channel c in [0, C)
    int64_t dst = blockIdx.x;
    int64_t c = threadIdx.x;
    if (dst >= N_nodes || c >= C) return;

    int32_t e_start = row_ptr[dst];
    int32_t e_end = row_ptr[dst + 1];

    float acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int32_t e = e_start; e < e_end; ++e) {
        int32_t src = src_idx[e];
        const float* x_row = x + (static_cast<int64_t>(src) * C + c) * 9;
        const float* w_row = w + (static_cast<int64_t>(e) * C + c) * 11;
        const float* sh_row = sh + static_cast<int64_t>(e) * 9;

        float xv[9], wv[11], sv[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) { xv[k] = x_row[k]; sv[k] = sh_row[k]; }
        #pragma unroll
        for (int k = 0; k < 11; ++k) wv[k] = w_row[k];

        #pragma unroll
        for (int idx = 0; idx < 83; ++idx) {
            acc[CG_I3[idx]] += CG_V[idx] * wv[CG_P[idx]] * xv[CG_I1[idx]] * sv[CG_I2[idx]];
        }
    }

    float* out_row = out + (dst * C + c) * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) out_row[k] = acc[k];
}
