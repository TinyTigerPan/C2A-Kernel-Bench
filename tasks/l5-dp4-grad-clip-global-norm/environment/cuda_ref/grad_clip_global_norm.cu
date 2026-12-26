// Reference SM90 CUDA + NCCL implementation:
// FSDP / Megatron-LM Sharded Global Gradient L2-Norm AllReduce + Non-Finite Guard + Fused Gradient Clipping
// Inspired by pytorch/pytorch (torch/nn/utils/clip_grad.py, MultiTensorApply)
#include <cuda_runtime.h>
#include <nccl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(cmd) do { \
    cudaError_t _cuda_err = (cmd); \
    if (_cuda_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_cuda_err)); \
        exit(1); \
    } \
} while (0)

#define NCCL_CHECK(cmd) do { \
    ncclResult_t _nccl_res = (cmd); \
    if (_nccl_res != ncclSuccess) { \
        fprintf(stderr, "NCCL error %s:%d: %s\n", __FILE__, __LINE__, ncclGetErrorString(_nccl_res)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__ bool is_finite_f32(float x) {
    uint32_t bits = __float_as_uint(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_or(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val |= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Pass 1: Single-pass float4 vectorized local squared-norm + non-finite detection
__global__ void grad_sqsum_nonfinite_kernel(
    const float* __restrict__ grad_shard,
    int64_t N_shard,
    float* __restrict__ local_sq_sum,
    int32_t* __restrict__ local_found_inf) {
    float thread_sq = 0.0f;
    int thread_inf = 0;

    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t vec_n = N_shard / 4;
    const float4* __restrict__ grad_v4 = reinterpret_cast<const float4*>(grad_shard);

    for (int64_t i = tid; i < vec_n; i += stride) {
        float4 v = grad_v4[i];
        bool f0 = is_finite_f32(v.x);
        bool f1 = is_finite_f32(v.y);
        bool f2 = is_finite_f32(v.z);
        bool f3 = is_finite_f32(v.w);
        if (f0) thread_sq += v.x * v.x; else thread_inf = 1;
        if (f1) thread_sq += v.y * v.y; else thread_inf = 1;
        if (f2) thread_sq += v.z * v.z; else thread_inf = 1;
        if (f3) thread_sq += v.w * v.w; else thread_inf = 1;
    }

    int64_t tail_base = vec_n * 4;
    for (int64_t i = tail_base + tid; i < N_shard; i += stride) {
        float x = grad_shard[i];
        if (is_finite_f32(x)) thread_sq += x * x;
        else thread_inf = 1;
    }

    thread_sq = warp_reduce_sum(thread_sq);
    thread_inf = warp_reduce_or(thread_inf);

    __shared__ float s_sq[32];
    __shared__ int s_inf[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    if (lane == 0) {
        s_sq[warp] = thread_sq;
        s_inf[warp] = thread_inf;
    }
    __syncthreads();

    if (warp == 0) {
        float b_sq = (lane < num_warps) ? s_sq[lane] : 0.0f;
        int b_inf = (lane < num_warps) ? s_inf[lane] : 0;
        b_sq = warp_reduce_sum(b_sq);
        b_inf = warp_reduce_or(b_inf);
        if (lane == 0) {
            if (b_sq != 0.0f) atomicAdd(local_sq_sum, b_sq);
            if (b_inf != 0) atomicMax(local_found_inf, 1);
        }
    }
}

// Pass 2: Out-of-place float4 vectorized clip scaling with non-finite zeroing
__global__ void grad_clip_scale_kernel(
    const float* __restrict__ grad_shard,
    const float* __restrict__ global_sq_sum,
    const int32_t* __restrict__ global_found_inf,
    float* __restrict__ grad_clipped,
    float* __restrict__ global_norm_out,
    int32_t* __restrict__ found_inf_out,
    int64_t N_shard,
    float max_norm,
    float eps) {
    int32_t fi = (global_found_inf[0] != 0) ? 1 : 0;
    float gnorm = (fi != 0) ? INFINITY : sqrtf(global_sq_sum[0]);
    float clip_coef = 0.0f;
    if (fi == 0) {
        float denom = gnorm + eps;
        float ratio = (denom > 0.0f) ? (max_norm / denom) : 1.0f;
        clip_coef = (ratio < 1.0f) ? ratio : 1.0f;
    }

    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        global_norm_out[0] = gnorm;
        found_inf_out[0] = fi;
    }

    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t vec_n = N_shard / 4;
    const float4* __restrict__ in_v4 = reinterpret_cast<const float4*>(grad_shard);
    float4* __restrict__ out_v4 = reinterpret_cast<float4*>(grad_clipped);

    if (fi != 0) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t i = tid; i < vec_n; i += stride) {
            out_v4[i] = z;
        }
        int64_t tail_base = vec_n * 4;
        for (int64_t i = tail_base + tid; i < N_shard; i += stride) {
            grad_clipped[i] = 0.0f;
        }
    } else {
        for (int64_t i = tid; i < vec_n; i += stride) {
            float4 v = in_v4[i];
            out_v4[i] = make_float4(v.x * clip_coef, v.y * clip_coef, v.z * clip_coef, v.w * clip_coef);
        }
        int64_t tail_base = vec_n * 4;
        for (int64_t i = tail_base + tid; i < N_shard; i += stride) {
            grad_clipped[i] = grad_shard[i] * clip_coef;
        }
    }
}

extern "C" void launch_grad_clip_pipeline(
    int nranks,
    const int* devs,
    ncclComm_t* comms,
    cudaStream_t* streams,
    float** d_grad,
    float** d_out,
    float** d_sq,
    int32_t** d_inf,
    float** d_gnorm,
    int32_t** d_finf,
    int64_t N_shard,
    float max_norm,
    float eps) {
    const int threads = 256;
    int blocks = (int)((N_shard / 4 + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    if (blocks > 512) blocks = 512;

    for (int r = 0; r < nranks; ++r) {
        CUDA_CHECK(cudaSetDevice(devs[r]));
        CUDA_CHECK(cudaMemsetAsync(d_sq[r], 0, sizeof(float), streams[r]));
        CUDA_CHECK(cudaMemsetAsync(d_inf[r], 0, sizeof(int32_t), streams[r]));
        if (N_shard > 0) {
            grad_sqsum_nonfinite_kernel<<<blocks, threads, 0, streams[r]>>>(
                d_grad[r], N_shard, d_sq[r], d_inf[r]);
        }
    }

    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < nranks; ++r) {
        NCCL_CHECK(ncclAllReduce(d_sq[r], d_sq[r], 1, ncclFloat32, ncclSum, comms[r], streams[r]));
        NCCL_CHECK(ncclAllReduce(d_inf[r], d_inf[r], 1, ncclInt32, ncclMax, comms[r], streams[r]));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (int r = 0; r < nranks; ++r) {
        CUDA_CHECK(cudaSetDevice(devs[r]));
        grad_clip_scale_kernel<<<blocks, threads, 0, streams[r]>>>(
            d_grad[r], d_sq[r], d_inf[r], d_out[r], d_gnorm[r], d_finf[r],
            N_shard, max_norm, eps);
    }
}
