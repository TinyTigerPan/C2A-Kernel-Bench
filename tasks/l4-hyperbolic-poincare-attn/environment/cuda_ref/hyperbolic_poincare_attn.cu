#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

template<int D>
__global__ void poincare_precompute_kv_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ nk_out,
    float* __restrict__ gamma_out,
    float* __restrict__ vkg_out,
    int BH, int N, float c) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int bh = blockIdx.y;
    if (j >= N || bh >= BH) return;
    int64_t off = ((int64_t)bh * N + j) * D;
    float nk = 0.0f, nv = 0.0f;
    #pragma unroll 8
    for (int d = 0; d < D; ++d) {
        float kv = k[off + d];
        float vv = v[off + d];
        nk += kv * kv;
        nv += vv * vv;
    }
    float k_scale = 2.0f / (1.0f + c * nv);
    float nvk = nv * k_scale * k_scale;
    float gamma = rsqrtf(fmaxf(1.0f - c * nvk, 1e-6f));
    nk_out[(int64_t)bh * N + j] = nk;
    gamma_out[(int64_t)bh * N + j] = gamma;
    float v_mult = k_scale * gamma;
    #pragma unroll 8
    for (int d = 0; d < D; ++d) {
        vkg_out[off + d] = v[off + d] * v_mult;
    }
}

template<int D>
__global__ void poincare_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ nk_buf,
    const float* __restrict__ gamma_buf,
    const float* __restrict__ vkg_buf,
    float* __restrict__ out,
    int BH, int N, float beta, float c) {
    constexpr int BK = 32;
    __shared__ float sk[BK][D];
    __shared__ float svkg[BK][D];
    __shared__ float snk[BK];
    __shared__ float sgam[BK];

    int tid = threadIdx.x; // 128 threads = 128 query rows!
    int i = blockIdx.x * 128 + tid;
    int bh = blockIdx.y;
    bool valid_q = (i < N && bh < BH);

    float qr[D];
    float num[D];
    float nq = 0.0f;
    int64_t q_off = ((int64_t)bh * N + (valid_q ? i : 0)) * D;
    #pragma unroll
    for (int d = 0; d < D; ++d) {
        float qv = valid_q ? q[q_off + d] : 0.0f;
        qr[d] = qv;
        num[d] = 0.0f;
        nq += qv * qv;
    }

    float one_m_cnq = 1.0f - c * nq;
    float inv_sqrt_c = rsqrtf(c);
    float mval = -1e30f;
    float den = 0.0f;

    for (int j0 = 0; j0 < N; j0 += BK) {
        int cnt = N - j0;
        if (cnt > BK) cnt = BK;
        for (int idx = tid; idx < cnt * D; idx += 128) {
            int jj = idx / D;
            int dd = idx % D;
            int64_t goff = ((int64_t)bh * N + j0 + jj) * D + dd;
            sk[jj][dd] = k[goff];
            svkg[jj][dd] = vkg_buf[goff];
        }
        if (tid < cnt) {
            snk[tid] = nk_buf[(int64_t)bh * N + j0 + tid];
            sgam[tid] = gamma_buf[(int64_t)bh * N + j0 + tid];
        }
        __syncthreads();

        if (valid_q) {
            for (int jj = 0; jj < cnt; ++jj) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; ++d) dot += qr[d] * sk[jj][d];
                float sqd = fmaxf(nq + snk[jj] - 2.0f * dot, 0.0f);
                float denom = fmaxf(one_m_cnq * (1.0f - c * snk[jj]), 1e-6f);
                float arg = fmaxf(1.0f + 2.0f * c * sqd / denom, 1.0f + 1e-6f);
                float d_h = inv_sqrt_c * __logf(arg + sqrtf(arg * arg - 1.0f));
                float logit = -beta * d_h;

                float m_new = fmaxf(mval, logit);
                float alpha = __expf(mval - m_new);
                float p = __expf(logit - m_new);
                den = den * alpha + p * sgam[jj];
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    num[d] = num[d] * alpha + p * svkg[jj][d];
                }
                mval = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_den = 1.0f / den;
        float nmk = 0.0f;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            num[d] *= inv_den;
            nmk += num[d] * num[d];
        }
        float p_scale = 1.0f / (1.0f + sqrtf(fmaxf(1.0f - c * nmk, 1e-6f)));
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            out[q_off + d] = num[d] * p_scale;
        }
    }
}

extern "C" void poincare_attn_forward_cuda(
    const void* q, const void* k, const void* v,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* out,
    int BH, int N, int D, float beta, float c) {
    dim3 grid((N + 127) / 128, BH);
    if (D == 32) {
        poincare_precompute_kv_kernel<32><<<grid, 128>>>(
            (const float*)k, (const float*)v, (float*)nk_buf, (float*)gamma_buf, (float*)vkg_buf, BH, N, c);
        poincare_attn_kernel<32><<<grid, 128>>>(
            (const float*)q, (const float*)k, (const float*)nk_buf, (const float*)gamma_buf, (const float*)vkg_buf,
            (float*)out, BH, N, beta, c);
    } else {
        poincare_precompute_kv_kernel<64><<<grid, 128>>>(
            (const float*)k, (const float*)v, (float*)nk_buf, (float*)gamma_buf, (float*)vkg_buf, BH, N, c);
        poincare_attn_kernel<64><<<grid, 128>>>(
            (const float*)q, (const float*)k, (const float*)nk_buf, (const float*)gamma_buf, (const float*)vkg_buf,
            (float*)out, BH, N, beta, c);
    }
}
