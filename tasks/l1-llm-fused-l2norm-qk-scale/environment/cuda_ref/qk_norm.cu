#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void fused_qk_rmsnorm_scale_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int64_t num_q_heads_total,
    int64_t num_k_heads_total,
    int64_t D, float scale, float eps
) {
    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int64_t total_heads = num_q_heads_total + num_k_heads_total;
    if (warp_id >= total_heads) return;

    const __nv_bfloat16* src;
    const __nv_bfloat16* w;
    __nv_bfloat16* dst;
    float mult;

    if (warp_id < num_q_heads_total) {
        src = q + warp_id * D;
        dst = q_out + warp_id * D;
        w = q_weight;
        mult = scale;
    } else {
        int64_t k_idx = warp_id - num_q_heads_total;
        src = k + k_idx * D;
        dst = k_out + k_idx * D;
        w = k_weight;
        mult = 1.0f;
    }

    if (D == 128) {
        uint2 v_raw = reinterpret_cast<const uint2*>(src)[lane];
        uint2 w_raw = reinterpret_cast<const uint2*>(w)[lane];
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float2 f0 = __bfloat1622float2(v2[0]), f1 = __bfloat1622float2(v2[1]);
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        float r = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps) * mult;
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        uint2 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        o2[0] = __float22bfloat162_rn(make_float2(f0.x * r * wf0.x, f0.y * r * wf0.y));
        o2[1] = __float22bfloat162_rn(make_float2(f1.x * r * wf1.x, f1.y * r * wf1.y));
        reinterpret_cast<uint2*>(dst)[lane] = out_raw;
    } else if (D == 256) {
        uint4 v_raw = reinterpret_cast<const uint4*>(src)[lane];
        uint4 w_raw = reinterpret_cast<const uint4*>(w)[lane];
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float2 f0 = __bfloat1622float2(v2[0]), f1 = __bfloat1622float2(v2[1]);
        float2 f2 = __bfloat1622float2(v2[2]), f3 = __bfloat1622float2(v2[3]);
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                 + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        float r = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps) * mult;
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 wf2 = __bfloat1622float2(w2[2]), wf3 = __bfloat1622float2(w2[3]);
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        o2[0] = __float22bfloat162_rn(make_float2(f0.x * r * wf0.x, f0.y * r * wf0.y));
        o2[1] = __float22bfloat162_rn(make_float2(f1.x * r * wf1.x, f1.y * r * wf1.y));
        o2[2] = __float22bfloat162_rn(make_float2(f2.x * r * wf2.x, f2.y * r * wf2.y));
        o2[3] = __float22bfloat162_rn(make_float2(f3.x * r * wf3.x, f3.y * r * wf3.y));
        reinterpret_cast<uint4*>(dst)[lane] = out_raw;
    } else {
        float sq = 0.0f;
        for (int64_t i = lane; i < D; i += 32) {
            float v = __bfloat162float(src[i]);
            sq += v * v;
        }
        float r = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(D) + eps) * mult;
        for (int64_t i = lane; i < D; i += 32) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * r * __bfloat162float(w[i]));
        }
    }
}

}  // namespace

extern "C" void launch_fused_qk_rmsnorm_scale(
    const void* q, const void* k,
    const void* q_weight, const void* k_weight,
    void* q_out, void* k_out,
    int64_t M, int64_t Hq, int64_t Hk, int64_t D,
    float scale, float eps, cudaStream_t stream
) {
    int64_t num_q = M * Hq;
    int64_t num_k = M * Hk;
    int64_t total_heads = num_q + num_k;
    if (total_heads <= 0 || D <= 0) return;
    constexpr int WARPS_PER_BLOCK = 8;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = static_cast<int>((total_heads + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    fused_qk_rmsnorm_scale_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q),
        reinterpret_cast<const __nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(q_weight),
        reinterpret_cast<const __nv_bfloat16*>(k_weight),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        num_q, num_k, D, scale, eps
    );
}
