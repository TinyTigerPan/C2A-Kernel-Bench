#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void vp_ce_max_target_kernel(
    GM_ADDR vocab_logits, GM_ADDR targets,
    GM_ADDR local_max, GM_ADDR local_target_logit,
    int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
    int64_t ignore_index) {
    // Starter stub
}

extern "C" __global__ __aicore__ void vp_ce_sumexp_kernel(
    GM_ADDR vocab_logits, GM_ADDR global_max, GM_ADDR local_sum_exp,
    int64_t M, int64_t V_local) {
    // Starter stub
}

extern "C" __global__ __aicore__ void vp_ce_finalize_kernel(
    GM_ADDR targets, GM_ADDR global_max, GM_ADDR global_sum_exp,
    GM_ADDR target_logit, GM_ADDR loss_out,
    int64_t M, int64_t ignore_index) {
    // Starter stub
}

void launch_vp_ce_max_target(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* targets,
    void* local_max, void* local_target_logit,
    int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
    int64_t ignore_index) {
    vp_ce_max_target_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(vocab_logits),
        reinterpret_cast<uint8_t*>(targets),
        reinterpret_cast<uint8_t*>(local_max),
        reinterpret_cast<uint8_t*>(local_target_logit),
        M, V_local, vocab_start, vocab_end, ignore_index);
}

void launch_vp_ce_sumexp(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* global_max, void* local_sum_exp,
    int64_t M, int64_t V_local) {
    vp_ce_sumexp_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(vocab_logits),
        reinterpret_cast<uint8_t*>(global_max),
        reinterpret_cast<uint8_t*>(local_sum_exp),
        M, V_local);
}

void launch_vp_ce_finalize(
    uint32_t blockDim, void* stream,
    void* targets, void* global_max, void* global_sum_exp,
    void* target_logit, void* loss_out,
    int64_t M, int64_t ignore_index) {
    vp_ce_finalize_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(targets),
        reinterpret_cast<uint8_t*>(global_max),
        reinterpret_cast<uint8_t*>(global_sum_exp),
        reinterpret_cast<uint8_t*>(target_logit),
        reinterpret_cast<uint8_t*>(loss_out),
        M, ignore_index);
}
