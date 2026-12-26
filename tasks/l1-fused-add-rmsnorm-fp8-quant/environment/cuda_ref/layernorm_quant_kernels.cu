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

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem_red) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    val = (threadIdx.x < num_warps) ? smem_red[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem_red[0] = val;
    __syncthreads();
    float out = smem_red[0];
    __syncthreads();
    return out;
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

__global__ void fused_add_rmsnorm_int8_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    __nv_bfloat16* __restrict__ x_res_out,
    int64_t M, int64_t H, float eps
) {
    int64_t row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_buf = smem + 32;

    const __nv_bfloat16* x_row = x + row * H;
    const __nv_bfloat16* r_row = residual + row * H;
    __nv_bfloat16* xr_row = x_res_out + row * H;
    int8_t* q_row = q_out + row * H;

    float sum_sq = 0.0f;
    if ((H & 7) == 0) {
        int64_t vec_h = H >> 3;
        const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
        const uint4* r_vec = reinterpret_cast<const uint4*>(r_row);
        uint4* xr_vec = reinterpret_cast<uint4*>(xr_row);
        for (int64_t i = threadIdx.x; i < vec_h; i += blockDim.x) {
            uint4 xv = x_vec[i], rv = r_vec[i], outv;
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
            float4 f_lo, f_hi;
            float2 a0 = __bfloat1622float2(x2[0]), b0 = __bfloat1622float2(r2[0]);
            o2[0] = __float22bfloat162_rn(make_float2(a0.x + b0.x, a0.y + b0.y));
            float2 c0 = __bfloat1622float2(o2[0]); f_lo.x = c0.x; f_lo.y = c0.y; sum_sq += c0.x * c0.x + c0.y * c0.y;
            float2 a1 = __bfloat1622float2(x2[1]), b1 = __bfloat1622float2(r2[1]);
            o2[1] = __float22bfloat162_rn(make_float2(a1.x + b1.x, a1.y + b1.y));
            float2 c1 = __bfloat1622float2(o2[1]); f_lo.z = c1.x; f_lo.w = c1.y; sum_sq += c1.x * c1.x + c1.y * c1.y;
            float2 a2 = __bfloat1622float2(x2[2]), b2 = __bfloat1622float2(r2[2]);
            o2[2] = __float22bfloat162_rn(make_float2(a2.x + b2.x, a2.y + b2.y));
            float2 c2 = __bfloat1622float2(o2[2]); f_hi.x = c2.x; f_hi.y = c2.y; sum_sq += c2.x * c2.x + c2.y * c2.y;
            float2 a3 = __bfloat1622float2(x2[3]), b3 = __bfloat1622float2(r2[3]);
            o2[3] = __float22bfloat162_rn(make_float2(a3.x + b3.x, a3.y + b3.y));
            float2 c3 = __bfloat1622float2(o2[3]); f_hi.z = c3.x; f_hi.w = c3.y; sum_sq += c3.x * c3.x + c3.y * c3.y;
            xr_vec[i] = outv;
            reinterpret_cast<float4*>(s_buf)[2 * i] = f_lo;
            reinterpret_cast<float4*>(s_buf)[2 * i + 1] = f_hi;
        }
    } else {
        for (int64_t i = threadIdx.x; i < H; i += blockDim.x) {
            __nv_bfloat16 v = __float2bfloat16_rn(__bfloat162float(x_row[i]) + __bfloat162float(r_row[i]));
            xr_row[i] = v;
            float vf = __bfloat162float(v);
            s_buf[i] = vf;
            sum_sq += vf * vf;
        }
    }

    float total_sq = block_reduce_sum(sum_sq, s_red);
    float rms_inv = rsqrtf(total_sq / static_cast<float>(H) + eps);

    float local_max = 0.0f;
    if ((H & 7) == 0) {
        int64_t vec_h = H >> 3;
        const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
        for (int64_t i = threadIdx.x; i < vec_h; i += blockDim.x) {
            uint4 wv = w_vec[i];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float4 f_lo = reinterpret_cast<float4*>(s_buf)[2 * i];
            float4 f_hi = reinterpret_cast<float4*>(s_buf)[2 * i + 1];
            float2 wf0 = __bfloat1622float2(w2[0]); f_lo.x *= rms_inv * wf0.x; f_lo.y *= rms_inv * wf0.y;
            float2 wf1 = __bfloat1622float2(w2[1]); f_lo.z *= rms_inv * wf1.x; f_lo.w *= rms_inv * wf1.y;
            float2 wf2 = __bfloat1622float2(w2[2]); f_hi.x *= rms_inv * wf2.x; f_hi.y *= rms_inv * wf2.y;
            float2 wf3 = __bfloat1622float2(w2[3]); f_hi.z *= rms_inv * wf3.x; f_hi.w *= rms_inv * wf3.y;
            local_max = fmaxf(local_max, fabsf(f_lo.x)); local_max = fmaxf(local_max, fabsf(f_lo.y));
            local_max = fmaxf(local_max, fabsf(f_lo.z)); local_max = fmaxf(local_max, fabsf(f_lo.w));
            local_max = fmaxf(local_max, fabsf(f_hi.x)); local_max = fmaxf(local_max, fabsf(f_hi.y));
            local_max = fmaxf(local_max, fabsf(f_hi.z)); local_max = fmaxf(local_max, fabsf(f_hi.w));
            reinterpret_cast<float4*>(s_buf)[2 * i] = f_lo;
            reinterpret_cast<float4*>(s_buf)[2 * i + 1] = f_hi;
        }
    } else {
        for (int64_t i = threadIdx.x; i < H; i += blockDim.x) {
            float y = s_buf[i] * rms_inv * __bfloat162float(weight[i]);
            s_buf[i] = y;
            local_max = fmaxf(local_max, fabsf(y));
        }
    }

    float row_amax = block_reduce_max(local_max, s_red);
    float clamped_amax = fmaxf(row_amax, 1e-6f);
    float scale = clamped_amax / 127.0f;
    float inv_scale = 127.0f / clamped_amax;
    if (threadIdx.x == 0) scale_out[row] = scale;

    if ((H & 7) == 0) {
        int64_t vec_h = H >> 3;
        int2* q_vec = reinterpret_cast<int2*>(q_row);
        for (int64_t i = threadIdx.x; i < vec_h; i += blockDim.x) {
            float4 f_lo = reinterpret_cast<float4*>(s_buf)[2 * i];
            float4 f_hi = reinterpret_cast<float4*>(s_buf)[2 * i + 1];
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
        for (int64_t i = threadIdx.x; i < H; i += blockDim.x) {
            q_row[i] = static_cast<int8_t>(fminf(fmaxf(rintf(s_buf[i] * inv_scale), -127.0f), 127.0f));
        }
    }
}

}  // namespace

extern "C" void launch_fused_add_rmsnorm_int8_quant(
    const void* x, const void* residual, const void* weight,
    void* q_out, void* scale_out, void* x_res_out,
    int64_t M, int64_t H, float eps, cudaStream_t stream
) {
    if (M <= 0 || H <= 0) return;
    int threads = (H >= 2048) ? 512 : 256;
    size_t smem_bytes = static_cast<size_t>(H + 32) * sizeof(float);
    fused_add_rmsnorm_int8_quant_kernel<<<static_cast<unsigned int>(M), threads, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(residual),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<int8_t*>(q_out),
        reinterpret_cast<float*>(scale_out),
        reinterpret_cast<__nv_bfloat16*>(x_res_out),
        M, H, eps
    );
}
