#include <cuda_runtime.h>
#include <stdint.h>

// Load-balanced merge-path / NNZ-partitioned CSR SpMM (dmlc/dgl style):
// Partitions NNZ evenly across thread blocks via binary search over row_ptr.
// Interior rows write directly with zero atomics; only boundary rows shared across
// adjacent blocks use atomicAdd. Handles extreme power-law hub degree skew cleanly!
__device__ __forceinline__ int upper_bound_row(const int32_t* __restrict__ row_ptr, int M, int target) {
    int lo = 0, hi = M;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (row_ptr[mid + 1] <= target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void csr_spmm_balanced_kernel(
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float* __restrict__ values,
    const float* __restrict__ B_mat,
    float* __restrict__ C_out,
    int M, int K, int N, int NNZ, int nnz_per_block) {
    const int e_start = blockIdx.x * nnz_per_block;
    if (e_start >= NNZ) return;
    const int e_end = min(e_start + nnz_per_block, NNZ);
    const int col_n = threadIdx.x; // blockDim.x == N (64 or 128)
    if (col_n >= N) return;

    int row = upper_bound_row(row_ptr, M, e_start);
    int cur_e = e_start;
    while (cur_e < e_end && row < M) {
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];
        int seg_end = min(row_end, e_end);
        if (cur_e < seg_end) {
            float acc = 0.0f;
            for (int e = cur_e; e < seg_end; ++e) {
                int c = col_idx[e];
                float v = values[e];
                acc = fmaf(v, B_mat[(size_t)c * N + col_n], acc);
            }
            bool is_partial = (cur_e > row_start) || (seg_end < row_end);
            if (is_partial) {
                atomicAdd(&C_out[(size_t)row * N + col_n], acc);
            } else {
                C_out[(size_t)row * N + col_n] = acc;
            }
            cur_e = seg_end;
        }
        row++;
    }
}

extern "C" void launch_csr_spmm_balanced(
    const int32_t* row_ptr, const int32_t* col_idx, const float* values,
    const float* B_mat, float* C_out,
    int M, int K, int N, int NNZ, cudaStream_t stream) {
    cudaMemsetAsync(C_out, 0, (size_t)M * N * sizeof(float), stream);
    if (NNZ == 0 || M == 0 || N == 0) return;
    int nnz_per_block = 64;
    int grid = (NNZ + nnz_per_block - 1) / nnz_per_block;
    csr_spmm_balanced_kernel<<<grid, N, 0, stream>>>(
        row_ptr, col_idx, values, B_mat, C_out, M, K, N, NNZ, nnz_per_block);
}
