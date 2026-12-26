#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

template<int D>
__global__ void sinkhorn_lse_step_kernel(
    const float* __restrict__ src,
    const float* __restrict__ dst,
    const float* __restrict__ pot_dst,
    const float* __restrict__ log_w_dst,
    float* __restrict__ pot_src_out,
    int B, int N_src, int N_dst, float eps) {
    // 64 rows per block (2 warps) -> high SM occupancy, 8-key unrolled micro-tile to avoid register spill
    constexpr int BK = 32;
    __shared__ float sdst[BK][D];
    __shared__ float sbias[BK];

    int tid = threadIdx.x; // 0..63
    int i = blockIdx.x * 64 + tid;
    int b = blockIdx.y;
    bool valid = (i < N_src && b < B);

    float inv_eps = 1.0f / eps;
    float xr[D];
    float x_n2 = 0.0f;
    int64_t x_off = ((int64_t)b * N_src + (valid ? i : 0)) * D;
    #pragma unroll
    for (int d = 0; d < D; ++d) {
        float v = valid ? src[x_off + d] : 0.0f;
        xr[d] = v * inv_eps;
        x_n2 += v * v;
    }
    float x_bias = -0.5f * x_n2 * inv_eps;

    float mval = -1e30f;
    float sval = 0.0f;

    for (int j0 = 0; j0 < N_dst; j0 += BK) {
        int cnt = N_dst - j0;
        if (cnt > BK) cnt = BK;
        const float4* dst4 = (const float4*)(dst + ((int64_t)b * N_dst + j0) * D);
        float4* sdst4 = (float4*)(&sdst[0][0]);
        int n4 = (cnt * D) >> 2;
        for (int idx = tid; idx < n4; idx += 64) {
            sdst4[idx] = dst4[idx];
        }
        __syncthreads();
        if (tid < cnt) {
            float yn2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                float yv = sdst[tid][d];
                yn2 += yv * yv;
            }
            int64_t goff = (int64_t)b * N_dst + j0 + tid;
            sbias[tid] = (pot_dst[goff] - 0.5f * yn2) * inv_eps + log_w_dst[goff];
        }
        __syncthreads();

        if (valid) {
            // Process 4 keys per step: only 4 regs, 1 rescale per 4 keys
            int jj = 0;
            for (; jj + 4 <= cnt; jj += 4) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    float xv = xr[d];
                    d0 += xv * sdst[jj + 0][d];
                    d1 += xv * sdst[jj + 1][d];
                    d2 += xv * sdst[jj + 2][d];
                    d3 += xv * sdst[jj + 3][d];
                }
                float v0 = x_bias + sbias[jj + 0] + d0;
                float v1 = x_bias + sbias[jj + 1] + d1;
                float v2 = x_bias + sbias[jj + 2] + d2;
                float v3 = x_bias + sbias[jj + 3] + d3;
                float tm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                float mn = fmaxf(mval, tm);
                sval = sval * __expf(mval - mn)
                     + __expf(v0 - mn) + __expf(v1 - mn)
                     + __expf(v2 - mn) + __expf(v3 - mn);
                mval = mn;
            }
            for (; jj < cnt; ++jj) {
                float d0 = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; ++d) d0 += xr[d] * sdst[jj][d];
                float v0 = x_bias + sbias[jj] + d0;
                float mn = fmaxf(mval, v0);
                sval = sval * __expf(mval - mn) + __expf(v0 - mn);
                mval = mn;
            }
        }
        __syncthreads();
    }

    if (valid) {
        pot_src_out[(int64_t)b * N_src + i] = -eps * (mval + __logf(sval));
    }
}

extern "C" void sinkhorn_log_ot_cuda(
    const void* x, const void* y,
    const void* log_a, const void* log_b,
    void* f_out, void* g_out,
    int B, int N, int M, int D, float eps, int n_iters) {
    cudaMemset(f_out, 0, (size_t)B * N * sizeof(float));
    cudaMemset(g_out, 0, (size_t)B * M * sizeof(float));
    dim3 grid_f((N + 63) / 64, B);
    dim3 grid_g((M + 63) / 64, B);
    for (int it = 0; it < n_iters; ++it) {
        if (D == 16) {
            sinkhorn_lse_step_kernel<16><<<grid_f, 64>>>((const float*)x, (const float*)y, (const float*)g_out, (const float*)log_b, (float*)f_out, B, N, M, eps);
            sinkhorn_lse_step_kernel<16><<<grid_g, 64>>>((const float*)y, (const float*)x, (const float*)f_out, (const float*)log_a, (float*)g_out, B, M, N, eps);
        } else if (D == 32) {
            sinkhorn_lse_step_kernel<32><<<grid_f, 64>>>((const float*)x, (const float*)y, (const float*)g_out, (const float*)log_b, (float*)f_out, B, N, M, eps);
            sinkhorn_lse_step_kernel<32><<<grid_g, 64>>>((const float*)y, (const float*)x, (const float*)f_out, (const float*)log_a, (float*)g_out, B, M, N, eps);
        } else {
            sinkhorn_lse_step_kernel<64><<<grid_f, 64>>>((const float*)x, (const float*)y, (const float*)g_out, (const float*)log_b, (float*)f_out, B, N, M, eps);
            sinkhorn_lse_step_kernel<64><<<grid_g, 64>>>((const float*)y, (const float*)x, (const float*)f_out, (const float*)log_a, (float*)g_out, B, M, N, eps);
        }
    }
}
