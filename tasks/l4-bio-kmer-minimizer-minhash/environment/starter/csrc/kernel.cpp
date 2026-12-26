#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void kmer_minimizer_kernel(
    GM_ADDR seqs_packed, GM_ADDR min_hashes, GM_ADDR min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w) {
    // TODO: Implement 2-bit DNA unpacking, canonical rolling k-mer,
    // minimap2 Thomas Wang 64-bit hash, and sliding-window minimizer extraction.
}

void launch_kmer_minimizer(
    uint32_t blockDim, void* stream,
    void* seqs_packed, void* min_hashes, void* min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w) {
    kmer_minimizer_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(seqs_packed),
        reinterpret_cast<uint8_t*>(min_hashes),
        reinterpret_cast<uint8_t*>(min_pos),
        B, L_bytes, k, w);
}
