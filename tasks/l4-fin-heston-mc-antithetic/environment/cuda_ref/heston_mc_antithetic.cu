#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Native CUDA sm_90 Heston Stochastic-Volatility Full-Truncation Euler MC + Antithetic Barrier Option
// Inspired by aurelienperez/gpu-heston-monte-carlo (Heston.cu)
// 1 block per option contract b; 256 threads stride over P_paths and block-reduce payoffs.

__global__ void heston_mc_antithetic_kernel(
    const float* __restrict__ spot,
    const float* __restrict__ strike,
    const float* __restrict__ barrier,
    const float* __restrict__ v0_arr,
    const float* __restrict__ kappa_arr,
    const float* __restrict__ theta_arr,
    const float* __restrict__ xi_arr,
    const float* __restrict__ rho_arr,
    const float* __restrict__ r_arr,
    const float* __restrict__ T_arr,
    const float* __restrict__ z1,   // [P_paths, N_steps]
    const float* __restrict__ z2,   // [P_paths, N_steps]
    float* __restrict__ option_price,
    int B, int P_paths, int N_steps)
{
    int b = blockIdx.x;
    if (b >= B) return;

    float S0 = spot[b];
    float K = strike[b];
    float B_bar = barrier[b];
    float v0 = v0_arr[b];
    float kappa = kappa_arr[b];
    float theta = theta_arr[b];
    float xi = xi_arr[b];
    float rho = rho_arr[b];
    float r = r_arr[b];
    float T = T_arr[b];

    float dt = T / (float)N_steps;
    float sqrt_dt = sqrtf(dt);
    float s1mrho2 = sqrtf(fmaxf(1.0f - rho * rho, 0.0f));
    float logS0 = logf(S0);
    float logB = logf(B_bar);
    float disc = expf(-r * T);

    float local_sum = 0.0f;
    for (int p = threadIdx.x; p < P_paths; p += blockDim.x) {
        const float* z1p = z1 + (size_t)p * N_steps;
        const float* z2p = z2 + (size_t)p * N_steps;

        float logS_p = logS0, v_p = v0, maxS_p = logS0;
        float logS_n = logS0, v_n = v0, maxS_n = logS0;

        for (int t = 0; t < N_steps; ++t) {
            float g1 = z1p[t];
            float g2 = z2p[t];
            float dW1 = sqrt_dt * g1;
            float dW2 = sqrt_dt * (rho * g1 + s1mrho2 * g2);

            // Positive path (+z1, +z2)
            float vp_pos = fmaxf(v_p, 0.0f);
            float sv_p = sqrtf(vp_pos);
            v_p += kappa * (theta - vp_pos) * dt + xi * sv_p * dW2;
            logS_p += (r - 0.5f * vp_pos) * dt + sv_p * dW1;
            if (logS_p > maxS_p) maxS_p = logS_p;

            // Antithetic path (-z1, -z2)
            float vn_pos = fmaxf(v_n, 0.0f);
            float sv_n = sqrtf(vn_pos);
            v_n += kappa * (theta - vn_pos) * dt - xi * sv_n * dW2;
            logS_n += (r - 0.5f * vn_pos) * dt - sv_n * dW1;
            if (logS_n > maxS_n) maxS_n = logS_n;
        }

        if (maxS_p < logB) {
            float pay = expf(logS_p) - K;
            if (pay > 0.0f) local_sum += pay;
        }
        if (maxS_n < logB) {
            float pay = expf(logS_n) - K;
            if (pay > 0.0f) local_sum += pay;
        }
    }

    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        option_price[b] = disc * (sdata[0] / (float)(2 * P_paths));
    }
}

extern "C" void launch_heston_mc_antithetic(
    const float* spot, const float* strike, const float* barrier,
    const float* v0, const float* kappa, const float* theta,
    const float* xi, const float* rho, const float* r, const float* T,
    const float* z1, const float* z2, float* option_price,
    int B, int P_paths, int N_steps, cudaStream_t stream)
{
    heston_mc_antithetic_kernel<<<B, 256, 0, stream>>>(
        spot, strike, barrier, v0, kappa, theta, xi, rho, r, T,
        z1, z2, option_price, B, P_paths, N_steps);
}
