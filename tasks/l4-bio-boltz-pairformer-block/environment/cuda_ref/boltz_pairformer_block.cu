#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float b2f(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

// Single-pass super-fused Boltz Pairformer Pair-Update Core:
// 1 block per pair (b, i, j), blockDim.x == C (64 or 128).
// Computes outgoing TriMul + incoming TriMul + 2 LayerNorms + 2 gates + residual +
// transition LayerNorm + SwiGLU MLP + residual completely in registers + shared memory!
__global__ void boltz_pairformer_fused_kernel(
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ out_ap, const __nv_bfloat16* __restrict__ out_ag,
    const __nv_bfloat16* __restrict__ out_bp, const __nv_bfloat16* __restrict__ out_bg,
    const __nv_bfloat16* __restrict__ out_g,
    const __nv_bfloat16* __restrict__ in_ap,  const __nv_bfloat16* __restrict__ in_ag,
    const __nv_bfloat16* __restrict__ in_bp,  const __nv_bfloat16* __restrict__ in_bg,
    const __nv_bfloat16* __restrict__ in_g,
    const float* __restrict__ ln_out_w, const float* __restrict__ ln_out_b,
    const float* __restrict__ ln_in_w,  const float* __restrict__ ln_in_b,
    const float* __restrict__ ln_tr_w,  const float* __restrict__ ln_tr_b,
    const __nv_bfloat16* __restrict__ w_gate, // [C, H]
    const __nv_bfloat16* __restrict__ w_up,   // [C, H]
    const __nv_bfloat16* __restrict__ w_down, // [H, C]
    __nv_bfloat16* __restrict__ z_out,
    int B, int N, int C, int H, float eps) {
    const int c = threadIdx.x;
    const int j = blockIdx.x;
    const int bi = blockIdx.y;
    const int b = bi / N;
    const int i = bi % N;
    if (b >= B || j >= N || c >= C) return;

    extern __shared__ float smem[]; // [C] h_norm + [H] act + [4] warp_reduce
    float* s_red  = smem;           // 8 floats
    float* s_h    = smem + 8;       // C floats
    float* s_act  = s_h + C;        // H floats

    const size_t bOff = (size_t)b * N * N * C;
    const size_t ijOff = bOff + ((size_t)i * N + j) * C + c;

    // 1. Outgoing + Incoming contractions simultaneously
    float acc_out = 0.0f;
    float acc_in  = 0.0f;
    const size_t iRowOff = bOff + (size_t)i * N * C + c;
    const size_t jRowOff = bOff + (size_t)j * N * C + c;
    for (int k = 0; k < N; ++k) {
        size_t ik = iRowOff + (size_t)k * C;
        size_t jk = jRowOff + (size_t)k * C;
        float ao = b2f(out_ap[ik]) * fast_sigmoid(b2f(out_ag[ik]));
        float bo = b2f(out_bp[jk]) * fast_sigmoid(b2f(out_bg[jk]));
        acc_out = fmaf(ao, bo, acc_out);

        size_t ki = bOff + ((size_t)k * N + i) * C + c;
        size_t kj = bOff + ((size_t)k * N + j) * C + c;
        float ai = b2f(in_ap[ki]) * fast_sigmoid(b2f(in_ag[ki]));
        float bi_v = b2f(in_bp[kj]) * fast_sigmoid(b2f(in_bg[kj]));
        acc_in = fmaf(ai, bi_v, acc_in);
    }

    auto block_sum = [&](float val) -> float {
        unsigned mask = 0xffffffffu;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(mask, val, off);
        int wid = c >> 5;
        int lane = c & 31;
        if (lane == 0) s_red[wid] = val;
        __syncthreads();
        float total = 0.0f;
        int nwarps = C >> 5;
        for (int w = 0; w < nwarps; ++w) total += s_red[w];
        __syncthreads();
        return total;
    };

    float invC = 1.0f / (float)C;

    // 2. Outgoing LayerNorm + gate
    float m_out = block_sum(acc_out) * invC;
    float d_out = acc_out - m_out;
    float v_out = block_sum(d_out * d_out) * invC;
    float tri_out = (d_out * rsqrtf(v_out + eps) * ln_out_w[c] + ln_out_b[c]) * fast_sigmoid(b2f(out_g[ijOff]));

    // 3. Incoming LayerNorm + gate
    float m_in = block_sum(acc_in) * invC;
    float d_in = acc_in - m_in;
    float v_in = block_sum(d_in * d_in) * invC;
    float tri_in = (d_in * rsqrtf(v_in + eps) * ln_in_w[c] + ln_in_b[c]) * fast_sigmoid(b2f(in_g[ijOff]));

    // 4. Residual + Transition LayerNorm
    float z_mid = b2f(z[ijOff]) + tri_out + tri_in;
    float m_tr = block_sum(z_mid) * invC;
    float d_tr = z_mid - m_tr;
    float v_tr = block_sum(d_tr * d_tr) * invC;
    s_h[c] = d_tr * rsqrtf(v_tr + eps) * ln_tr_w[c] + ln_tr_b[c];
    __syncthreads();

    // 5. SwiGLU Transition: g = h @ w_gate, u = h @ w_up, act = silu(g) * u
    for (int h_idx = c; h_idx < H; h_idx += C) {
        float g_val = 0.0f;
        float u_val = 0.0f;
        for (int k = 0; k < C; ++k) {
            float hk = s_h[k];
            g_val = fmaf(hk, b2f(w_gate[(size_t)k * H + h_idx]), g_val);
            u_val = fmaf(hk, b2f(w_up[(size_t)k * H + h_idx]), u_val);
        }
        s_act[h_idx] = (g_val * fast_sigmoid(g_val)) * u_val;
    }
    __syncthreads();

    // 6. Down projection + residual
    float down = 0.0f;
    for (int h_idx = 0; h_idx < H; ++h_idx) {
        down = fmaf(s_act[h_idx], b2f(w_down[(size_t)h_idx * C + c]), down);
    }
    z_out[ijOff] = __float2bfloat16_rn(z_mid + down);
}

extern "C" void launch_boltz_pairformer(
    const void* z,
    const void* out_ap, const void* out_ag, const void* out_bp, const void* out_bg, const void* out_g,
    const void* in_ap,  const void* in_ag,  const void* in_bp,  const void* in_bg,  const void* in_g,
    const float* ln_out_w, const float* ln_out_b,
    const float* ln_in_w,  const float* ln_in_b,
    const float* ln_tr_w,  const float* ln_tr_b,
    const void* w_gate, const void* w_up, const void* w_down,
    void* z_out,
    int B, int N, int C, int H, float eps, cudaStream_t stream) {
    dim3 grid(N, B * N);
    size_t smem = (8 + C + H) * sizeof(float);
    boltz_pairformer_fused_kernel<<<grid, C, smem, stream>>>(
        (const __nv_bfloat16*)z,
        (const __nv_bfloat16*)out_ap, (const __nv_bfloat16*)out_ag,
        (const __nv_bfloat16*)out_bp, (const __nv_bfloat16*)out_bg, (const __nv_bfloat16*)out_g,
        (const __nv_bfloat16*)in_ap,  (const __nv_bfloat16*)in_ag,
        (const __nv_bfloat16*)in_bp,  (const __nv_bfloat16*)in_bg,  (const __nv_bfloat16*)in_g,
        ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
        (const __nv_bfloat16*)w_gate, (const __nv_bfloat16*)w_up, (const __nv_bfloat16*)w_down,
        (__nv_bfloat16*)z_out, B, N, C, H, eps);
}
