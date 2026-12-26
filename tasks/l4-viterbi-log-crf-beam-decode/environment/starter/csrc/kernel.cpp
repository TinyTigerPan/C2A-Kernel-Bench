#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void viterbi_log_crf_kernel(
    GM_ADDR trans_scores, GM_ADDR init_scores, GM_ADDR backptr_ws,
    GM_ADDR best_path, GM_ADDR best_score,
    int32_t B, int32_t T, int32_t S) {
    // Starter stub: implement Ascend C Viterbi Log-CRF Decoding + Traceback here.
}

void launch_viterbi_log_crf(
    uint32_t blockDim, void* stream,
    void* trans_scores, void* init_scores, void* backptr_ws,
    void* best_path, void* best_score,
    int32_t B, int32_t T, int32_t S) {
    viterbi_log_crf_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(trans_scores), reinterpret_cast<uint8_t*>(init_scores),
        reinterpret_cast<uint8_t*>(backptr_ws), reinterpret_cast<uint8_t*>(best_path),
        reinterpret_cast<uint8_t*>(best_score), B, T, S);
}
