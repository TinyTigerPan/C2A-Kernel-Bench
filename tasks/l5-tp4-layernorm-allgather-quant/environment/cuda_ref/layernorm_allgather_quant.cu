// Reference SM90 CUDA + NCCL operator:
// Sequence-Parallel -> Tensor-Parallel Fused Residual-Add + RMSNorm +
// Dynamic Per-Token Symmetric INT8 Quantization + Compressed INT8 AllGather.
// Inspired by vllm-project/vllm (csrc/layernorm_quant_kernels.cu).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#ifdef WITH_NCCL
#include <nccl.h>
#endif

namespace {

constexpr int MAX_SMEM_H = 8192;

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

__device__ __forceinline__ float block_reduce_sum(float val, float* shared_buf) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared_buf[wid] = val;
    __syncthreads();
    float total = (threadIdx.x < num_warps) ? shared_buf[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) shared_buf[0] = total;
    __syncthreads();
    return shared_buf[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared_buf) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) shared_buf[wid] = val;
    __syncthreads();
    float best = (threadIdx.x < num_warps) ? shared_buf[lane] : 0.0f;
    if (wid == 0) best = warp_reduce_max(best);
    if (threadIdx.x == 0) shared_buf[0] = best;
    __syncthreads();
    return shared_buf[0];
}

// Fast SMEM-cached path for H <= MAX_SMEM_H (single HBM read of x/residual/weight)
__global__ void fused_add_rmsnorm_int8_quant_smem_kernel(
    const __nv_bfloat16* __restrict__ x_local,
    const __nv_bfloat16* __restrict__ residual_local,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q_local,
    float* __restrict__ scale_local,
    __nv_bfloat16* __restrict__ x_res_local,
    int64_t M_local,
    int64_t H,
    float eps) {
    extern __shared__ float smem[];
    float* red_buf = smem;          // [32]
    float* y_buf = smem + 32;       // [H]

    int64_t row = blockIdx.x;
    if (row >= M_local) return;
    int64_t base = row * H;

    // Pass 1: x_res = bf16(fp32(x) + fp32(residual)), write x_res, compute sum_sq
    float local_sq = 0.0f;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float xv = __bfloat162float(x_local[base + col]);
        float rv = __bfloat162float(residual_local[base + col]);
        __nv_bfloat16 xr_bf16 = __float2bfloat16_rn(xv + rv);
        x_res_local[base + col] = xr_bf16;
        float xrf = __bfloat162float(xr_bf16);
        y_buf[col] = xrf;
        local_sq += xrf * xrf;
    }

    float sum_sq = block_reduce_sum(local_sq, red_buf);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);

    // Pass 2: y = x_res * inv_rms * weight, compute row absmax
    float local_amax = 0.0f;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float wv = __bfloat162float(weight[col]);
        float yv = y_buf[col] * inv_rms * wv;
        y_buf[col] = yv;
        local_amax = fmaxf(local_amax, fabsf(yv));
    }

    float amax = block_reduce_max(local_amax, red_buf);
    float clamped = fmaxf(amax, 1e-6f);
    float scale = clamped / 127.0f;
    float inv_scale = 127.0f / clamped;
    if (threadIdx.x == 0) {
        scale_local[row] = scale;
    }

    // Pass 3: quantize y -> int8
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float qf = rintf(y_buf[col] * inv_scale);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        q_local[base + col] = static_cast<int8_t>(static_cast<int>(qf));
    }
}

// Streaming fallback for arbitrary H > MAX_SMEM_H (zero shared-memory overflow)
__global__ void fused_add_rmsnorm_int8_quant_large_kernel(
    const __nv_bfloat16* __restrict__ x_local,
    const __nv_bfloat16* __restrict__ residual_local,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q_local,
    float* __restrict__ scale_local,
    __nv_bfloat16* __restrict__ x_res_local,
    int64_t M_local,
    int64_t H,
    float eps) {
    __shared__ float red_buf[32];

    int64_t row = blockIdx.x;
    if (row >= M_local) return;
    int64_t base = row * H;

    float local_sq = 0.0f;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float xv = __bfloat162float(x_local[base + col]);
        float rv = __bfloat162float(residual_local[base + col]);
        __nv_bfloat16 xr_bf16 = __float2bfloat16_rn(xv + rv);
        x_res_local[base + col] = xr_bf16;
        float xrf = __bfloat162float(xr_bf16);
        local_sq += xrf * xrf;
    }
    float sum_sq = block_reduce_sum(local_sq, red_buf);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);

    float local_amax = 0.0f;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float xrf = __bfloat162float(x_res_local[base + col]);
        float wv = __bfloat162float(weight[col]);
        local_amax = fmaxf(local_amax, fabsf(xrf * inv_rms * wv));
    }
    float amax = block_reduce_max(local_amax, red_buf);
    float clamped = fmaxf(amax, 1e-6f);
    float scale = clamped / 127.0f;
    float inv_scale = 127.0f / clamped;
    if (threadIdx.x == 0) {
        scale_local[row] = scale;
    }

    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float xrf = __bfloat162float(x_res_local[base + col]);
        float wv = __bfloat162float(weight[col]);
        float qf = rintf((xrf * inv_rms * wv) * inv_scale);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        q_local[base + col] = static_cast<int8_t>(static_cast<int>(qf));
    }
}

}  // namespace

extern "C" void launch_fused_add_rmsnorm_int8_quant_cuda(
    const void* x_local,
    const void* residual_local,
    const void* weight,
    void* q_local,
    void* scale_local,
    void* x_res_local,
    int64_t M_local,
    int64_t H,
    float eps,
    cudaStream_t stream) {
    if (M_local <= 0 || H <= 0) return;
    int threads = 256;
    if (H >= 2048) threads = 512;
    if (H <= MAX_SMEM_H) {
        size_t smem_bytes = static_cast<size_t>(32 + H) * sizeof(float);
        fused_add_rmsnorm_int8_quant_smem_kernel<<<static_cast<uint32_t>(M_local), threads, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x_local),
            static_cast<const __nv_bfloat16*>(residual_local),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<int8_t*>(q_local),
            static_cast<float*>(scale_local),
            static_cast<__nv_bfloat16*>(x_res_local),
            M_local, H, eps);
    } else {
        fused_add_rmsnorm_int8_quant_large_kernel<<<static_cast<uint32_t>(M_local), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_local),
            static_cast<const __nv_bfloat16*>(residual_local),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<int8_t*>(q_local),
            static_cast<float*>(scale_local),
            static_cast<__nv_bfloat16*>(x_res_local),
            M_local, H, eps);
    }
}

#ifdef WITH_NCCL
extern "C" void tp4_layernorm_allgather_quant_nccl(
    const void* x_local,
    const void* residual_local,
    const void* weight,
    void* q_local_buf,
    void* scale_local_buf,
    void* q_full,
    void* scale_full,
    void* x_res_local,
    int64_t M_local,
    int64_t H,
    float eps,
    ncclComm_t comm,
    cudaStream_t stream) {
    if (M_local <= 0 || H <= 0) return;
    launch_fused_add_rmsnorm_int8_quant_cuda(
        x_local, residual_local, weight,
        q_local_buf, scale_local_buf, x_res_local,
        M_local, H, eps, stream);
    ncclGroupStart();
    ncclAllGather(q_local_buf, q_full, static_cast<size_t>(M_local * H), ncclInt8, comm, stream);
    ncclAllGather(scale_local_buf, scale_full, static_cast<size_t>(M_local), ncclFloat32, comm, stream);
    ncclGroupEnd();
}
#endif
