// Reference SM90 CUDA + NCCL implementation for TP4 Vocab-Parallel Cross-Entropy
// Inspired by NVIDIA/Megatron-LM (megatron/core/tensor_parallel/vocab_parallel_cross_entropy.cu)
//
// Pipeline per rank r in [0, world - 1] owning vocab slice [vocab_start, vocab_end):
//   1. vocab_parallel_ce_max_target_kernel: per-row FP32 local_max and local_target_logit extraction
//   2. NCCL FP32 AllReduce(MAX) on global_max + AllReduce(SUM) on target_logit
//   3. vocab_parallel_ce_sumexp_kernel: per-row FP32 local_sum_exp = sum_v exp(logits[m, v] - global_max[m])
//   4. NCCL FP32 AllReduce(SUM) on global_sum_exp
//   5. vocab_parallel_ce_finalize_kernel: loss[m] = (targets[m] == ignore_index) ? 0.0f
//                                                  : (global_max[m] - target_logit[m]) + logf(global_sum_exp[m])

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_THREADS / WARP_SIZE;

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

}  // namespace

__global__ void vocab_parallel_ce_max_target_kernel(
    const __nv_bfloat16* __restrict__ vocab_logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ local_max,
    float* __restrict__ local_target_logit,
    int64_t M,
    int64_t V_local,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t ignore_index) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;

    const __nv_bfloat16* row_ptr = vocab_logits + row * V_local;
    float tmax = -INFINITY;

    if ((V_local & 1) == 0 && ((reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u)) {
        const __nv_bfloat162* row2 = reinterpret_cast<const __nv_bfloat162*>(row_ptr);
        int64_t V2 = V_local >> 1;
        for (int64_t i = threadIdx.x; i < V2; i += blockDim.x) {
            float2 f2 = __bfloat1622float2(row2[i]);
            tmax = fmaxf(tmax, fmaxf(f2.x, f2.y));
        }
    } else {
        for (int64_t v = threadIdx.x; v < V_local; v += blockDim.x) {
            tmax = fmaxf(tmax, __bfloat162float(row_ptr[v]));
        }
    }

    tmax = warp_reduce_max(tmax);
    __shared__ float smem[NUM_WARPS];
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = tmax;
    __syncthreads();

    if (wid == 0) {
        float val = (lane < NUM_WARPS) ? smem[lane] : -INFINITY;
        val = warp_reduce_max(val);
        if (lane == 0) {
            local_max[row] = val;
            int64_t tgt = targets[row];
            float tgt_val = 0.0f;
            if (tgt != ignore_index && tgt >= vocab_start && tgt < vocab_end) {
                tgt_val = __bfloat162float(row_ptr[tgt - vocab_start]);
            }
            local_target_logit[row] = tgt_val;
        }
    }
}

__global__ void vocab_parallel_ce_sumexp_kernel(
    const __nv_bfloat16* __restrict__ vocab_logits,
    const float* __restrict__ global_max,
    float* __restrict__ local_sum_exp,
    int64_t M,
    int64_t V_local) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;

    const __nv_bfloat16* row_ptr = vocab_logits + row * V_local;
    const float gmax = global_max[row];
    float tsum = 0.0f;

    if ((V_local & 1) == 0 && ((reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u)) {
        const __nv_bfloat162* row2 = reinterpret_cast<const __nv_bfloat162*>(row_ptr);
        int64_t V2 = V_local >> 1;
        for (int64_t i = threadIdx.x; i < V2; i += blockDim.x) {
            float2 f2 = __bfloat1622float2(row2[i]);
            tsum += expf(f2.x - gmax) + expf(f2.y - gmax);
        }
    } else {
        for (int64_t v = threadIdx.x; v < V_local; v += blockDim.x) {
            tsum += expf(__bfloat162float(row_ptr[v]) - gmax);
        }
    }

    tsum = warp_reduce_sum(tsum);
    __shared__ float smem[NUM_WARPS];
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = tsum;
    __syncthreads();

    if (wid == 0) {
        float val = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            local_sum_exp[row] = val;
        }
    }
}

__global__ void vocab_parallel_ce_finalize_kernel(
    const int64_t* __restrict__ targets,
    const float* __restrict__ global_max,
    const float* __restrict__ global_sum_exp,
    const float* __restrict__ target_logit,
    float* __restrict__ loss_out,
    int64_t M,
    int64_t ignore_index) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= M) return;
    if (targets[row] == ignore_index) {
        loss_out[row] = 0.0f;
    } else {
        loss_out[row] = (global_max[row] - target_logit[row]) + logf(global_sum_exp[row]);
    }
}

extern "C" {

void launch_vp_ce_max_target(
    const void* vocab_logits,
    const void* targets,
    void* local_max,
    void* local_target_logit,
    int64_t M,
    int64_t V_local,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t ignore_index,
    cudaStream_t stream) {
    if (M <= 0 || V_local <= 0) return;
    vocab_parallel_ce_max_target_kernel<<<static_cast<unsigned int>(M), BLOCK_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(vocab_logits),
        reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<float*>(local_max),
        reinterpret_cast<float*>(local_target_logit),
        M, V_local, vocab_start, vocab_end, ignore_index);
}

void launch_vp_ce_sumexp(
    const void* vocab_logits,
    const void* global_max,
    void* local_sum_exp,
    int64_t M,
    int64_t V_local,
    cudaStream_t stream) {
    if (M <= 0 || V_local <= 0) return;
    vocab_parallel_ce_sumexp_kernel<<<static_cast<unsigned int>(M), BLOCK_THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(vocab_logits),
        reinterpret_cast<const float*>(global_max),
        reinterpret_cast<float*>(local_sum_exp),
        M, V_local);
}

void launch_vp_ce_finalize(
    const void* targets,
    const void* global_max,
    const void* global_sum_exp,
    const void* target_logit,
    void* loss_out,
    int64_t M,
    int64_t ignore_index,
    cudaStream_t stream) {
    if (M <= 0) return;
    unsigned int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((M + threads - 1) / threads);
    vocab_parallel_ce_finalize_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<const float*>(global_max),
        reinterpret_cast<const float*>(global_sum_exp),
        reinterpret_cast<const float*>(target_logit),
        reinterpret_cast<float*>(loss_out),
        M, ignore_index);
}

}  // extern "C"
