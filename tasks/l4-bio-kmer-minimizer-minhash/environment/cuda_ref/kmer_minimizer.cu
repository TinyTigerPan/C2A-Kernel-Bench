#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ uint64_t minimap2_hash64(uint64_t key, uint64_t mask) {
    key = (~key + (key << 21)) & mask;
    key = key ^ (key >> 24);
    key = ((key + (key << 3)) + (key << 8)) & mask;
    key = key ^ (key >> 14);
    key = ((key + (key << 2)) + (key << 4)) & mask;
    key = key ^ (key >> 28);
    key = (key + (key << 31)) & mask;
    return key;
}

__device__ __forceinline__ uint64_t compute_kmer_hash(
    const uint8_t* __restrict__ read_bytes, int32_t pos, int32_t k, uint64_t mask) {
    uint64_t fwd = 0ULL;
    uint64_t rev = 0ULL;
    int32_t shift_top = 2 * (k - 1);
    for (int32_t t = 0; t < k; ++t) {
        int32_t p = pos + t;
        uint64_t base = (static_cast<uint64_t>(read_bytes[p >> 2]) >> (2 * (p & 3))) & 3ULL;
        fwd = ((fwd << 2) | base) & mask;
        rev = (rev >> 2) | ((base ^ 3ULL) << shift_top);
    }
    uint64_t canon = (fwd < rev) ? fwd : rev;
    return minimap2_hash64(canon, mask);
}

__global__ void kmer_minimizer_kernel(
    const uint8_t* __restrict__ seqs_packed,
    int64_t* __restrict__ min_hashes,
    int32_t* __restrict__ min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w) {
    constexpr int32_t BLOCK_W = 256;
    extern __shared__ uint64_t s_hash[];

    int32_t b = blockIdx.y;
    if (b >= B) return;
    int32_t L = L_bytes * 4;
    int32_t n_kmer = L - k + 1;
    int32_t n_win = n_kmer - w + 1;
    int32_t w_base = blockIdx.x * BLOCK_W;
    if (w_base >= n_win) return;

    const uint8_t* read_bytes = seqs_packed + static_cast<int64_t>(b) * L_bytes;
    uint64_t mask = (k == 32) ? ~0ULL : ((1ULL << (2 * k)) - 1ULL);

    int32_t need = min(BLOCK_W + w - 1, n_kmer - w_base);
    for (int32_t idx = threadIdx.x; idx < need; idx += BLOCK_W) {
        s_hash[idx] = compute_kmer_hash(read_bytes, w_base + idx, k, mask);
    }
    __syncthreads();

    int32_t j = w_base + threadIdx.x;
    if (j < n_win) {
        uint64_t best_h = s_hash[threadIdx.x];
        int32_t best_p = j;
        for (int32_t d = 1; d < w; ++d) {
            uint64_t h = s_hash[threadIdx.x + d];
            if (h < best_h) {
                best_h = h;
                best_p = j + d;
            }
        }
        int64_t out_idx = static_cast<int64_t>(b) * n_win + j;
        min_hashes[out_idx] = static_cast<int64_t>(best_h);
        min_pos[out_idx] = best_p;
    }
}

extern "C" void launch_kmer_minimizer(
    const uint8_t* seqs_packed, int64_t* min_hashes, int32_t* min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w, cudaStream_t stream) {
    int32_t n_win = L_bytes * 4 - k - w + 2;
    if (B <= 0 || n_win <= 0) return;
    constexpr int32_t BLOCK_W = 256;
    dim3 grid((n_win + BLOCK_W - 1) / BLOCK_W, B);
    dim3 block(BLOCK_W);
    size_t smem = static_cast<size_t>(BLOCK_W + w - 1) * sizeof(uint64_t);
    kmer_minimizer_kernel<<<grid, block, smem, stream>>>(
        seqs_packed, min_hashes, min_pos, B, L_bytes, k, w);
}
