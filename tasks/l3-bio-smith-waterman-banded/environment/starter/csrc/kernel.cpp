#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void smith_waterman_banded_kernel(
    GM_ADDR query, GM_ADDR target, GM_ADDR max_score, GM_ADDR end_pos,
    int32_t B, int32_t L,
    int32_t match_score, int32_t mismatch_pen,
    int32_t gap_open, int32_t gap_ext, int32_t band_w) {
    // Starter stub: implement Ascend C Banded Smith-Waterman affine-gap kernel here.
}

void launch_smith_waterman_banded(
    uint32_t blockDim, void* stream,
    void* query, void* target, void* max_score, void* end_pos,
    int32_t B, int32_t L,
    int32_t match_score, int32_t mismatch_pen,
    int32_t gap_open, int32_t gap_ext, int32_t band_w) {
    smith_waterman_banded_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query), reinterpret_cast<uint8_t*>(target),
        reinterpret_cast<uint8_t*>(max_score), reinterpret_cast<uint8_t*>(end_pos),
        B, L, match_score, mismatch_pen, gap_open, gap_ext, band_w);
}
