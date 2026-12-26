#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

__global__ void viterbi_log_crf_kernel(
    const float* __restrict__ trans_scores, // [B, T, S, 4]
    const float* __restrict__ init_scores,  // [B, S]
    uint8_t* __restrict__ backptr,          // [B, T, S]
    int32_t* __restrict__ best_path,        // [B, T]
    float* __restrict__ best_score,         // [B]
    int B, int T, int S
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int stride = S >> 2;

    extern __shared__ float smem[];
    float* cur = smem;
    float* nxt = smem + S;

    const float* init_b = init_scores + (size_t)b * S;
    for (int s = tid; s < S; s += blockDim.x) {
        cur[s] = init_b[s];
    }
    __syncthreads();

    uint8_t* bp_b = backptr + (size_t)b * T * S;
    const float* tr_b = trans_scores + (size_t)b * T * S * 4;

    for (int t = 0; t < T; ++t) {
        const float* tr_t = tr_b + (size_t)t * S * 4;
        uint8_t* bp_t = bp_b + (size_t)t * S;
        for (int d = tid; d < S; d += blockDim.x) {
            int q = d >> 2;
            int base = d & 3;
            float best_v = cur[q] + tr_t[q * 4 + base];
            uint8_t best_r = 0;
            #pragma unroll
            for (int r = 1; r < 4; ++r) {
                int p = q + r * stride;
                float v = cur[p] + tr_t[p * 4 + base];
                if (v > best_v) {
                    best_v = v;
                    best_r = (uint8_t)r;
                }
            }
            nxt[d] = best_v;
            bp_t[d] = best_r;
        }
        __syncthreads();
        float* tmp = cur; cur = nxt; nxt = tmp;
    }

    // Argmax + traceback on thread 0 (S <= 1024)
    if (tid == 0) {
        float best_v = cur[0];
        int best_s = 0;
        for (int s = 1; s < S; ++s) {
            if (cur[s] > best_v) {
                best_v = cur[s];
                best_s = s;
            }
        }
        best_score[b] = best_v;
        int32_t* path_b = best_path + (size_t)b * T;
        int cur_s = best_s;
        for (int t = T - 1; t >= 0; --t) {
            path_b[t] = cur_s & 3;
            uint8_t r = bp_b[(size_t)t * S + cur_s];
            cur_s = (cur_s >> 2) + ((int)r) * stride;
        }
    }
}

extern "C" void launch_viterbi_log_crf(
    const float* trans_scores, const float* init_scores, uint8_t* backptr,
    int32_t* best_path, float* best_score, int B, int T, int S, void* stream
) {
    int threads = (S <= 256) ? 256 : 512;
    size_t smem_bytes = 2 * S * sizeof(float);
    viterbi_log_crf_kernel<<<B, threads, smem_bytes, (cudaStream_t)stream>>>(
        trans_scores, init_scores, backptr, best_path, best_score, B, T, S);
}
