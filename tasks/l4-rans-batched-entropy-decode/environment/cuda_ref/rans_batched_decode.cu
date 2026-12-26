#include <cuda_runtime.h>
#include <cstdint>

__global__ void rans_batched_decode_kernel(
    const uint8_t* __restrict__ stream_bytes,
    const int64_t* __restrict__ init_state,
    const int32_t* __restrict__ stream_pos,
    const int32_t* __restrict__ cdf,
    uint8_t* __restrict__ symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms) {
    __shared__ int32_t s_cdf[257];
    __shared__ uint8_t s_sym[4096];
    __shared__ uint16_t s_freq[4096];
    __shared__ uint16_t s_bias[4096];

    for (int32_t i = threadIdx.x; i < 257; i += blockDim.x) {
        s_cdf[i] = cdf[i];
    }
    __syncthreads();

    for (int32_t slot = threadIdx.x; slot < 4096; slot += blockDim.x) {
        int32_t lo = 0, hi = 256;
        while (lo + 1 < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (s_cdf[mid] <= slot) lo = mid;
            else hi = mid;
        }
        s_sym[slot] = static_cast<uint8_t>(lo);
        s_freq[slot] = static_cast<uint16_t>(s_cdf[lo + 1] - s_cdf[lo]);
        s_bias[slot] = static_cast<uint16_t>(slot - s_cdf[lo]);
    }
    __syncthreads();

    int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    uint32_t state = static_cast<uint32_t>(init_state[b]);
    int32_t pos = stream_pos[b];
    const uint8_t* lane_bytes = stream_bytes + static_cast<int64_t>(b) * max_bytes;
    uint8_t* lane_out = symbols + static_cast<int64_t>(b) * n_syms;

    for (int32_t t = 0; t < n_syms; ++t) {
        uint32_t slot = state & 4095u;
        uint8_t sym = s_sym[slot];
        uint32_t freq = s_freq[slot];
        uint32_t bias = s_bias[slot];
        state = freq * (state >> 12) + bias;
        while (state < (1u << 16)) {
            state = (state << 8) | static_cast<uint32_t>(lane_bytes[pos++]);
        }
        lane_out[t] = sym;
    }
}

extern "C" void launch_rans_decode(
    const uint8_t* stream_bytes, const int64_t* init_state, const int32_t* stream_pos,
    const int32_t* cdf, uint8_t* symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms, cudaStream_t stream) {
    if (B <= 0 || n_syms <= 0) return;
    int32_t threads = 256;
    int32_t blocks = (B + threads - 1) / threads;
    rans_batched_decode_kernel<<<blocks, threads, 0, stream>>>(
        stream_bytes, init_state, stream_pos, cdf, symbols, B, max_bytes, n_syms);
}
