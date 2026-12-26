#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem_red) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    val = (threadIdx.x < num_warps) ? smem_red[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_max(val);
    if (threadIdx.x == 0) smem_red[0] = val;
    __syncthreads();
    float out = smem_red[0];
    __syncthreads();
    return out;
}

__global__ void swiglu_per_row_int8_quant_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int64_t M, int64_t D
) {
    int64_t row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_act = smem + 32;

    const __nv_bfloat16* gate_row = gate_up + row * (2 * D);
    const __nv_bfloat16* up_row = gate_row + D;
    int8_t* q_row = q_out + row * D;

    float local_max = 0.0f;
    if ((D & 7) == 0) {
        int64_t vec_d = D >> 3;
        const uint4* g_vec = reinterpret_cast<const uint4*>(gate_row);
        const uint4* u_vec = reinterpret_cast<const uint4*>(up_row);
        for (int64_t i = threadIdx.x; i < vec_d; i += blockDim.x) {
            uint4 gv = g_vec[i], uv = u_vec[i];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float4 f_lo, f_hi;
            float2 gf0 = __bfloat1622float2(g2[0]), uf0 = __bfloat1622float2(u2[0]);
            f_lo.x = silu_f(gf0.x) * uf0.x; f_lo.y = silu_f(gf0.y) * uf0.y;
            float2 gf1 = __bfloat1622float2(g2[1]), uf1 = __bfloat1622float2(u2[1]);
            f_lo.z = silu_f(gf1.x) * uf1.x; f_lo.w = silu_f(gf1.y) * uf1.y;
            float2 gf2 = __bfloat1622float2(g2[2]), uf2 = __bfloat1622float2(u2[2]);
            f_hi.x = silu_f(gf2.x) * uf2.x; f_hi.y = silu_f(gf2.y) * uf2.y;
            float2 gf3 = __bfloat1622float2(g2[3]), uf3 = __bfloat1622float2(u2[3]);
            f_hi.z = silu_f(gf3.x) * uf3.x; f_hi.w = silu_f(gf3.y) * uf3.y;
            local_max = fmaxf(local_max, fabsf(f_lo.x)); local_max = fmaxf(local_max, fabsf(f_lo.y));
            local_max = fmaxf(local_max, fabsf(f_lo.z)); local_max = fmaxf(local_max, fabsf(f_lo.w));
            local_max = fmaxf(local_max, fabsf(f_hi.x)); local_max = fmaxf(local_max, fabsf(f_hi.y));
            local_max = fmaxf(local_max, fabsf(f_hi.z)); local_max = fmaxf(local_max, fabsf(f_hi.w));
            reinterpret_cast<float4*>(s_act)[2 * i] = f_lo;
            reinterpret_cast<float4*>(s_act)[2 * i + 1] = f_hi;
        }
    } else {
        for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
            float v = silu_f(__bfloat162float(gate_row[i])) * __bfloat162float(up_row[i]);
            s_act[i] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }

    float row_amax = block_reduce_max(local_max, s_red);
    float clamped_amax = fmaxf(row_amax, 1e-6f);
    float scale = clamped_amax / 127.0f;
    float inv_scale = 127.0f / clamped_amax;
    if (threadIdx.x == 0) scale_out[row] = scale;

    if ((D & 7) == 0) {
        int64_t vec_d = D >> 3;
        int2* q_vec = reinterpret_cast<int2*>(q_row);
        for (int64_t i = threadIdx.x; i < vec_d; i += blockDim.x) {
            float4 f_lo = reinterpret_cast<float4*>(s_act)[2 * i];
            float4 f_hi = reinterpret_cast<float4*>(s_act)[2 * i + 1];
            int8_t vals[8];
            vals[0] = static_cast<int8_t>(fminf(fmaxf(rintf(f_lo.x * inv_scale), -127.0f), 127.0f));
            vals[1] = static_cast<int8_t>(fminf(fmaxf(rintf(f_lo.y * inv_scale), -127.0f), 127.0f));
            vals[2] = static_cast<int8_t>(fminf(fmaxf(rintf(f_lo.z * inv_scale), -127.0f), 127.0f));
            vals[3] = static_cast<int8_t>(fminf(fmaxf(rintf(f_lo.w * inv_scale), -127.0f), 127.0f));
            vals[4] = static_cast<int8_t>(fminf(fmaxf(rintf(f_hi.x * inv_scale), -127.0f), 127.0f));
            vals[5] = static_cast<int8_t>(fminf(fmaxf(rintf(f_hi.y * inv_scale), -127.0f), 127.0f));
            vals[6] = static_cast<int8_t>(fminf(fmaxf(rintf(f_hi.z * inv_scale), -127.0f), 127.0f));
            vals[7] = static_cast<int8_t>(fminf(fmaxf(rintf(f_hi.w * inv_scale), -127.0f), 127.0f));
            q_vec[i] = *reinterpret_cast<int2*>(vals);
        }
    } else {
        for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
            q_row[i] = static_cast<int8_t>(fminf(fmaxf(rintf(s_act[i] * inv_scale), -127.0f), 127.0f));
        }
    }
}

}  // namespace

extern "C" void launch_swiglu_per_row_int8_quant(
    const void* gate_up, void* q_out, void* scale_out,
    int64_t M, int64_t D, cudaStream_t stream
) {
    if (M <= 0 || D <= 0) return;
    int threads = (D >= 2048) ? 512 : 256;
    size_t smem_bytes = static_cast<size_t>(D + 32) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(swiglu_per_row_int8_quant_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes));
    }
    swiglu_per_row_int8_quant_kernel<<<static_cast<unsigned int>(M), threads, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up),
        reinterpret_cast<int8_t*>(q_out),
        reinterpret_cast<float*>(scale_out),
        M, D
    );
}
