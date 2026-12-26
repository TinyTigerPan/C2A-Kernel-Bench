#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

constexpr int D_DIM = 128;
constexpr int CT = 2, CY = 4, CX = 4, CUB = 32;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

__global__ void vsa_pack_pool_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ q_cub,
    __nv_bfloat16* __restrict__ k_cub,
    __nv_bfloat16* __restrict__ v_cub,
    float* __restrict__ q_pool,
    float* __restrict__ k_pool,
    int BH, int T, int Y, int X, int NT, int NY, int NX) {
    int bh = blockIdx.y;
    int c  = blockIdx.x;
    int M  = NT * NY * NX;
    if (bh >= BH || c >= M) return;
    int d = threadIdx.x; // 0..127

    int tb = c / (NY * NX);
    int rem = c % (NY * NX);
    int yb = rem / NX;
    int xb = rem % NX;

    float qsum = 0.0f, ksum = 0.0f;
    int64_t bh_off = (int64_t)bh * T * Y * X;
    int64_t cub_base = ((int64_t)bh * M + c) * CUB;
    for (int dt = 0; dt < CT; ++dt) {
        int t = tb * CT + dt;
        for (int dy = 0; dy < CY; ++dy) {
            int y = yb * CY + dy;
            for (int dx = 0; dx < CX; ++dx) {
                int x = xb * CX + dx;
                int s = (dt * CY + dy) * CX + dx;
                int64_t src_idx = (bh_off + ((int64_t)t * Y + y) * X + x) * D_DIM + d;
                int64_t dst_idx = (cub_base + s) * D_DIM + d;
                __nv_bfloat16 qv = q[src_idx];
                __nv_bfloat16 kv = k[src_idx];
                __nv_bfloat16 vv = v[src_idx];
                q_cub[dst_idx] = qv;
                k_cub[dst_idx] = kv;
                v_cub[dst_idx] = vv;
                qsum += __bfloat162float(qv);
                ksum += __bfloat162float(kv);
            }
        }
    }
    int64_t pool_idx = ((int64_t)bh * M + c) * D_DIM + d;
    q_pool[pool_idx] = qsum * (1.0f / 32.0f);
    k_pool[pool_idx] = ksum * (1.0f / 32.0f);
}

__global__ void vsa_route_topk_kernel(
    const float* __restrict__ q_pool,
    const float* __restrict__ k_pool,
    int32_t* __restrict__ topk_ids,
    int BH, int M, int K_eff) {
    int bh = blockIdx.y;
    int c  = blockIdx.x;
    if (bh >= BH || c >= M) return;

    extern __shared__ float scores[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const float4* qp4 = (const float4*)(q_pool + ((int64_t)bh * M + c) * D_DIM);
    float4 qv = qp4[lane];

    for (int m = warp_id; m < M; m += 4) {
        const float4* kp4 = (const float4*)(k_pool + ((int64_t)bh * M + m) * D_DIM);
        float4 kv = kp4[lane];
        float acc = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        for (int mask = 16; mask > 0; mask >>= 1)
            acc += __shfl_xor_sync(0xffffffff, acc, mask);
        if (lane == 0) scores[m] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int64_t out_off = ((int64_t)bh * M + c) * K_eff;
        for (int k = 0; k < K_eff; ++k) {
            float best_val = -1e38f;
            int best_id = 0;
            for (int m = 0; m < M; ++m) {
                float sc = scores[m];
                if (sc > best_val) {
                    best_val = sc;
                    best_id = m;
                }
            }
            topk_ids[out_off + k] = best_id;
            scores[best_id] = -1e38f;
        }
    }
}

__global__ void vsa_sparse_attn_kernel(
    const __nv_bfloat16* __restrict__ q_cub,
    const __nv_bfloat16* __restrict__ k_cub,
    const __nv_bfloat16* __restrict__ v_cub,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out,
    int BH, int T, int Y, int X, int NT, int NY, int NX, int K_eff) {
    int bh = blockIdx.y;
    int c  = blockIdx.x;
    int M  = NT * NY * NX;
    if (bh >= BH || c >= M) return;

    // 16 warps = 512 threads; each warp handles 2 query tokens; vectorized 128-bit smem loads
    __shared__ __nv_bfloat16 sk[CUB * D_DIM];
    __shared__ __nv_bfloat16 sv[CUB * D_DIM];

    int tid = threadIdx.x; // 0..511
    int warp_id = tid >> 5; // 0..15
    int lane = tid & 31;

    float q0[4], q1[4];
    float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0};
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    int64_t q_base = ((int64_t)bh * M + c) * CUB;
    int s0 = warp_id;
    int s1 = warp_id + 16;
    const __nv_bfloat162* qp0 = (const __nv_bfloat162*)(q_cub + (q_base + s0) * D_DIM);
    const __nv_bfloat162* qp1 = (const __nv_bfloat162*)(q_cub + (q_base + s1) * D_DIM);
    float2 f0a = __bfloat1622float2(qp0[lane * 2 + 0]);
    float2 f0b = __bfloat1622float2(qp0[lane * 2 + 1]);
    q0[0] = f0a.x * INV_SQRT_128; q0[1] = f0a.y * INV_SQRT_128;
    q0[2] = f0b.x * INV_SQRT_128; q0[3] = f0b.y * INV_SQRT_128;
    float2 f1a = __bfloat1622float2(qp1[lane * 2 + 0]);
    float2 f1b = __bfloat1622float2(qp1[lane * 2 + 1]);
    q1[0] = f1a.x * INV_SQRT_128; q1[1] = f1a.y * INV_SQRT_128;
    q1[2] = f1b.x * INV_SQRT_128; q1[3] = f1b.y * INV_SQRT_128;

    int64_t tk_off = ((int64_t)bh * M + c) * K_eff;
    for (int tk = 0; tk < K_eff; ++tk) {
        int kid = topk_ids[tk_off + tk];
        int64_t kv_base = ((int64_t)bh * M + kid) * CUB * D_DIM;
        // 4096 bf16 = 512 int4 -> 1 int4 per thread!
        ((int4*)sk)[tid] = ((const int4*)(k_cub + kv_base))[tid];
        ((int4*)sv)[tid] = ((const int4*)(v_cub + kv_base))[tid];
        __syncthreads();

        const __nv_bfloat162* sk2 = (const __nv_bfloat162*)sk;
        const __nv_bfloat162* sv2 = (const __nv_bfloat162*)sv;
        #pragma unroll 4
        for (int j = 0; j < CUB; ++j) {
            float2 ka = __bfloat1622float2(sk2[j * 64 + lane * 2 + 0]);
            float2 kb = __bfloat1622float2(sk2[j * 64 + lane * 2 + 1]);
            float2 va = __bfloat1622float2(sv2[j * 64 + lane * 2 + 0]);
            float2 vb = __bfloat1622float2(sv2[j * 64 + lane * 2 + 1]);

            float d0 = q0[0]*ka.x + q0[1]*ka.y + q0[2]*kb.x + q0[3]*kb.y;
            float d1 = q1[0]*ka.x + q1[1]*ka.y + q1[2]*kb.x + q1[3]*kb.y;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                d0 += __shfl_xor_sync(0xffffffff, d0, mask);
                d1 += __shfl_xor_sync(0xffffffff, d1, mask);
            }
            float mn0 = fmaxf(m0, d0);
            float a0 = __expf(m0 - mn0);
            float p0 = __expf(d0 - mn0);
            l0 = l0 * a0 + p0;
            o0[0] = o0[0]*a0 + p0*va.x; o0[1] = o0[1]*a0 + p0*va.y;
            o0[2] = o0[2]*a0 + p0*vb.x; o0[3] = o0[3]*a0 + p0*vb.y;
            m0 = mn0;

            float mn1 = fmaxf(m1, d1);
            float a1 = __expf(m1 - mn1);
            float p1 = __expf(d1 - mn1);
            l1 = l1 * a1 + p1;
            o1[0] = o1[0]*a1 + p1*va.x; o1[1] = o1[1]*a1 + p1*va.y;
            o1[2] = o1[2]*a1 + p1*vb.x; o1[3] = o1[3]*a1 + p1*vb.y;
            m1 = mn1;
        }
        __syncthreads();
    }

    int tb = c / (NY * NX);
    int rem = c % (NY * NX);
    int yb = rem / NX;
    int xb = rem % NX;
    int64_t bh_off = (int64_t)bh * T * Y * X;

    auto write_tok = [&](int s, float* o, float inv_l) {
        int dt = s / (CY * CX);
        int srem = s % (CY * CX);
        int dy = srem / CX;
        int dx = srem % CX;
        int64_t dst_off = (bh_off + ((int64_t)(tb*CT+dt) * Y + (yb*CY+dy)) * X + (xb*CX+dx)) * D_DIM + lane * 4;
        out[dst_off + 0] = __float2bfloat16(o[0] * inv_l);
        out[dst_off + 1] = __float2bfloat16(o[1] * inv_l);
        out[dst_off + 2] = __float2bfloat16(o[2] * inv_l);
        out[dst_off + 3] = __float2bfloat16(o[3] * inv_l);
    };
    write_tok(s0, o0, 1.0f / l0);
    write_tok(s1, o1, 1.0f / l1);
}

extern "C" void vsa_3d_forward_cuda(
    const void* q, const void* k, const void* v,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool, void* topk_ids, void* out,
    int BH, int T, int Y, int X, int topk) {
    int NT = T / CT, NY = Y / CY, NX = X / CX;
    int M = NT * NY * NX;
    int K_eff = topk < M ? topk : M;
    dim3 grid(M, BH);
    vsa_pack_pool_kernel<<<grid, 128>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
        (__nv_bfloat16*)q_cub, (__nv_bfloat16*)k_cub, (__nv_bfloat16*)v_cub,
        (float*)q_pool, (float*)k_pool, BH, T, Y, X, NT, NY, NX);
    vsa_route_topk_kernel<<<grid, 128, M * sizeof(float)>>>(
        (const float*)q_pool, (const float*)k_pool, (int32_t*)topk_ids, BH, M, K_eff);
    vsa_sparse_attn_kernel<<<grid, 512>>>(
        (const __nv_bfloat16*)q_cub, (const __nv_bfloat16*)k_cub, (const __nv_bfloat16*)v_cub,
        (const int32_t*)topk_ids, (__nv_bfloat16*)out, BH, T, Y, X, NT, NY, NX, K_eff);
}
