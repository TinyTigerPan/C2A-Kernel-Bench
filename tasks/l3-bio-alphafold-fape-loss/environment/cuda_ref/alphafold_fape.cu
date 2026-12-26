#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

__global__ void alphafold_fape_loss_kernel(
    const float* __restrict__ R_pred,
    const float* __restrict__ t_pred,
    const float* __restrict__ x_pred,
    const float* __restrict__ R_true,
    const float* __restrict__ t_true,
    const float* __restrict__ x_true,
    float* __restrict__ out,
    int B, int N, float clamp_dist, float eps) {
    int frame_id = blockIdx.x;
    int b = frame_id / N;
    int i = frame_id % N;
    if (b >= B) return;

    const float* Rp = R_pred + ((int64_t)b * N + i) * 9;
    const float* tp = t_pred + ((int64_t)b * N + i) * 3;
    const float* Rt = R_true + ((int64_t)b * N + i) * 9;
    const float* tt = t_true + ((int64_t)b * N + i) * 3;

    float rp00 = Rp[0], rp01 = Rp[1], rp02 = Rp[2];
    float rp10 = Rp[3], rp11 = Rp[4], rp12 = Rp[5];
    float rp20 = Rp[6], rp21 = Rp[7], rp22 = Rp[8];
    float tp0 = tp[0], tp1 = tp[1], tp2 = tp[2];

    float rt00 = Rt[0], rt01 = Rt[1], rt02 = Rt[2];
    float rt10 = Rt[3], rt11 = Rt[4], rt12 = Rt[5];
    float rt20 = Rt[6], rt21 = Rt[7], rt22 = Rt[8];
    float tt0 = tt[0], tt1 = tt[1], tt2 = tt[2];

    const float* xp_base = x_pred + (int64_t)b * N * 3;
    const float* xt_base = x_true + (int64_t)b * N * 3;

    float sum = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float dpx = xp_base[j * 3 + 0] - tp0;
        float dpy = xp_base[j * 3 + 1] - tp1;
        float dpz = xp_base[j * 3 + 2] - tp2;

        float lpx = rp00 * dpx + rp10 * dpy + rp20 * dpz;
        float lpy = rp01 * dpx + rp11 * dpy + rp21 * dpz;
        float lpz = rp02 * dpx + rp12 * dpy + rp22 * dpz;

        float dtx = xt_base[j * 3 + 0] - tt0;
        float dty = xt_base[j * 3 + 1] - tt1;
        float dtz = xt_base[j * 3 + 2] - tt2;

        float ltx = rt00 * dtx + rt10 * dty + rt20 * dtz;
        float lty = rt01 * dtx + rt11 * dty + rt21 * dtz;
        float ltz = rt02 * dtx + rt12 * dty + rt22 * dtz;

        float ex = lpx - ltx;
        float ey = lpy - lty;
        float ez = lpz - ltz;

        float dist = sqrtf(ex * ex + ey * ey + ez * ez + eps);
        sum += fminf(dist, clamp_dist);
    }

    // Warp + block reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) {
            out[(int64_t)b * N + i] = v / ((float)N * clamp_dist);
        }
    }
}

torch::Tensor alphafold_fape_loss_cuda(
    torch::Tensor R_pred,
    torch::Tensor t_pred,
    torch::Tensor x_pred,
    torch::Tensor R_true,
    torch::Tensor t_true,
    torch::Tensor x_true,
    double clamp_dist,
    double eps) {
    int B = R_pred.size(0);
    int N = R_pred.size(1);
    auto out = torch::empty({B, N}, R_pred.options());
    if (B == 0 || N == 0) return out;
    int threads = 256;
    int blocks = B * N;
    alphafold_fape_loss_kernel<<<blocks, threads>>>(
        R_pred.data_ptr<float>(),
        t_pred.data_ptr<float>(),
        x_pred.data_ptr<float>(),
        R_true.data_ptr<float>(),
        t_true.data_ptr<float>(),
        x_true.data_ptr<float>(),
        out.data_ptr<float>(),
        B, N, (float)clamp_dist, (float)eps);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alphafold_fape_loss", &alphafold_fape_loss_cuda, "AlphaFold3 FAPE Loss CUDA");
}
