#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

constexpr int MAX_BAND_SLOTS = 132; // supports band_w <= 64 (2*64+1 = 129)

__global__ void smith_waterman_banded_kernel(
    const uint8_t* __restrict__ query,
    const uint8_t* __restrict__ target,
    int32_t* __restrict__ max_score,
    int32_t* __restrict__ end_pos,
    int B, int L,
    int match_score, int mismatch_pen,
    int gap_open, int gap_ext, int band_w) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const uint8_t* q = query + (int64_t)b * L;
    const uint8_t* t = target + (int64_t)b * L;

    int32_t H_prev[MAX_BAND_SLOTS];
    int32_t F_prev[MAX_BAND_SLOTS];
    int W = 2 * band_w + 1;

    for (int k = 0; k < W; ++k) {
        H_prev[k] = 0;
        F_prev[k] = 0;
    }

    int32_t best_score = 0;
    int32_t best_i = 0;
    int32_t best_j = 0;

    for (int i = 1; i <= L; ++i) {
        uint8_t qi = q[i - 1];
        int j_start = i - band_w;
        if (j_start < 1) j_start = 1;
        int j_end = i + band_w;
        if (j_end > L) j_end = L;

        int32_t e_val = 0;
        int32_t h_left = 0;

        // Note: slot index for cell (i, j) is k = j - i + band_w in [0, 2*band_w]
        // Cell (i-1, j-1) has slot k = (j-1) - (i-1) + band_w = j - i + band_w (SAME k!)
        // Cell (i-1, j) has slot k_up = j - (i-1) + band_w = k + 1
        // Cell (i, j-1) has slot k - 1 (computed just before in this row!)
        for (int j = j_start; j <= j_end; ++j) {
            int k = j - i + band_w;
            int32_t h_diag = H_prev[k];
            int32_t h_up = (k + 1 < W) ? H_prev[k + 1] : 0;
            int32_t f_up = (k + 1 < W) ? F_prev[k + 1] : 0;

            int32_t sub = (qi == t[j - 1]) ? match_score : mismatch_pen;

            int32_t e_cur = 0;
            if (k > 0 && j > 1) {
                int32_t e1 = h_left + gap_open;
                int32_t e2 = e_val + gap_ext;
                e_cur = e1 > e2 ? e1 : e2;
                if (e_cur < 0) e_cur = 0;
            }

            int32_t f_cur = 0;
            if (k + 1 < W && i > 1) {
                int32_t f1 = h_up + gap_open;
                int32_t f2 = f_up + gap_ext;
                f_cur = f1 > f2 ? f1 : f2;
                if (f_cur < 0) f_cur = 0;
            }

            int32_t h_cur = h_diag + sub;
            if (e_cur > h_cur) h_cur = e_cur;
            if (f_cur > h_cur) h_cur = f_cur;
            if (h_cur < 0) h_cur = 0;

            H_prev[k] = h_cur;
            F_prev[k] = f_cur;
            h_left = h_cur;
            e_val = e_cur;

            if (h_cur > best_score) {
                best_score = h_cur;
                best_i = i;
                best_j = j;
            }
        }
    }

    max_score[b] = best_score;
    end_pos[b * 2 + 0] = best_i;
    end_pos[b * 2 + 1] = best_j;
}

std::pair<torch::Tensor, torch::Tensor> smith_waterman_banded_cuda(
    torch::Tensor query,
    torch::Tensor target,
    int64_t match_score,
    int64_t mismatch_pen,
    int64_t gap_open,
    int64_t gap_ext,
    int64_t band_w) {
    int B = query.size(0);
    int L = query.size(1);
    auto opts = query.options().dtype(torch::kInt32);
    auto max_score = torch::empty({B}, opts);
    auto end_pos = torch::empty({B, 2}, opts);
    if (B == 0) return {max_score, end_pos};
    int threads = 128;
    int blocks = (B + threads - 1) / threads;
    smith_waterman_banded_kernel<<<blocks, threads>>>(
        query.data_ptr<uint8_t>(),
        target.data_ptr<uint8_t>(),
        max_score.data_ptr<int32_t>(),
        end_pos.data_ptr<int32_t>(),
        B, L,
        (int)match_score, (int)mismatch_pen,
        (int)gap_open, (int)gap_ext, (int)band_w);
    return {max_score, end_pos};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("smith_waterman_banded", &smith_waterman_banded_cuda, "Banded Smith-Waterman Affine-Gap CUDA");
}
