#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

// Native SM90 CUDA Reference: Fused Online Cross-Entropy + Z-Loss (Large-Vocab LLM Training)
// Derived from Liger-Kernel (fused_cross_entropy)

struct OnlineState {
    float m;
    float d;
};

__device__ __forceinline__ OnlineState combine_online(OnlineState a, OnlineState b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float m_new = fmaxf(a.m, b.m);
    float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
    return {m_new, d_new};
}

__global__ void fused_cross_entropy_zloss_kernel(
    const __nv_bfloat16* __restrict__ logits,  // [M, V]
    const int64_t* __restrict__ targets,       // [M]
    float* __restrict__ loss_out,              // [M]
    float* __restrict__ lse_out,               // [M]
    int64_t M, int64_t V,
    float z_loss_weight, int64_t ignore_index)
{
    int64_t row = blockIdx.x;
    if (row >= M) return;

    int64_t tgt = targets[row];
    if (tgt == ignore_index) {
        if (threadIdx.x == 0) {
            loss_out[row] = 0.0f;
            lse_out[row] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* row_ptr = logits + row * V;
    OnlineState st = {-FLT_MAX, 0.0f};

    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        float x = __bfloat162float(row_ptr[v]);
        float m_new = fmaxf(st.m, x);
        st.d = (st.d == 0.0f) ? 1.0f : (st.d * expf(st.m - m_new) + expf(x - m_new));
        st.m = m_new;
    }

    // Warp reduction
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        OnlineState other;
        other.m = __shfl_xor_sync(0xffffffff, st.m, offset);
        other.d = __shfl_xor_sync(0xffffffff, st.d, offset);
        st = combine_online(st, other);
    }

    __shared__ float sm_m[32];
    __shared__ float sm_d[32];
    if (lane == 0) {
        sm_m[warp_id] = st.m;
        sm_d[warp_id] = st.d;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = blockDim.x >> 5;
        OnlineState wst = (lane < num_warps) ? OnlineState{sm_m[lane], sm_d[lane]} : OnlineState{-FLT_MAX, 0.0f};
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            OnlineState other;
            other.m = __shfl_xor_sync(0xffffffff, wst.m, offset);
            other.d = __shfl_xor_sync(0xffffffff, wst.d, offset);
            wst = combine_online(wst, other);
        }
        if (lane == 0) {
            float lse = wst.m + logf(wst.d);
            float tgt_val = __bfloat162float(row_ptr[tgt]);
            float loss = (lse - tgt_val) + z_loss_weight * lse * lse;
            lse_out[row] = lse;
            loss_out[row] = loss;
        }
    }
}

extern "C" void launch_fused_cross_entropy_zloss(
    const void* logits, const int64_t* targets,
    float* loss_out, float* lse_out,
    int64_t M, int64_t V,
    float z_loss_weight, int64_t ignore_index,
    cudaStream_t stream)
{
    if (M <= 0 || V <= 0) return;
    int threads = 256;
    if (V >= 32768) threads = 512;
    fused_cross_entropy_zloss_kernel<<<static_cast<unsigned int>(M), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits), targets,
        loss_out, lse_out, M, V, z_loss_weight, ignore_index);
}
