#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SE(3)-Equivariant Invariant Point Attention (AlphaFold2 Algorithm 22 / OpenFold)
// Fused rigid-frame point transforms + scalar/point/pair-bias online softmax + inverse frame transform
__global__ void se3_ipa_kernel(
    const float* __restrict__ R,         // [B, N, 3, 3]
    const float* __restrict__ t,         // [B, N, 3]
    const float* __restrict__ q_s,       // [B, H, N, C]
    const float* __restrict__ k_s,       // [B, H, N, C]
    const float* __restrict__ v_s,       // [B, H, N, C]
    const float* __restrict__ q_p,       // [B, H, N, P_qk, 3]
    const float* __restrict__ k_p,       // [B, H, N, P_qk, 3]
    const float* __restrict__ v_p,       // [B, H, N, P_v, 3]
    const float* __restrict__ pair_bias, // [B, H, N, N]
    const float* __restrict__ gamma,     // [H]
    float* __restrict__ out_s,           // [B, H, N, C]
    float* __restrict__ out_p,           // [B, H, N, P_v, 3]
    float* __restrict__ out_p_norm,      // [B, H, N, P_v]
    int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_rows = B * H * N;
    if (row >= total_rows) return;

    int64_t i = row % N;
    int64_t bh = row / N;
    int64_t h = bh % H;
    int64_t b = bh / H;
    int64_t bh_n = bh * N;

    const float* Ri = R + (b * N + i) * 9;
    const float* ti = t + (b * N + i) * 3;
    float r00 = Ri[0], r01 = Ri[1], r02 = Ri[2];
    float r10 = Ri[3], r11 = Ri[4], r12 = Ri[5];
    float r20 = Ri[6], r21 = Ri[7], r22 = Ri[8];
    float tix = ti[0], tiy = ti[1], tiz = ti[2];

    float inv_sqrt_c = rsqrtf(static_cast<float>(C));
    float half_gamma = 0.5f * gamma[h];

    float qs_loc[32];
    const float* qs_ptr = q_s + row * C;
    for (int32_t c = 0; c < C; ++c) qs_loc[c] = qs_ptr[c] * inv_sqrt_c;

    float qp_glob[8][3];
    const float* qp_ptr = q_p + row * P_qk * 3;
    for (int32_t p = 0; p < P_qk; ++p) {
        float px = qp_ptr[p * 3 + 0], py = qp_ptr[p * 3 + 1], pz = qp_ptr[p * 3 + 2];
        qp_glob[p][0] = r00 * px + r01 * py + r02 * pz + tix;
        qp_glob[p][1] = r10 * px + r11 * py + r12 * pz + tiy;
        qp_glob[p][2] = r20 * px + r21 * py + r22 * pz + tiz;
    }

    float acc_s[32];
    for (int32_t c = 0; c < C; ++c) acc_s[c] = 0.0f;
    float acc_p[12][3];
    for (int32_t p = 0; p < P_v; ++p) { acc_p[p][0] = 0.0f; acc_p[p][1] = 0.0f; acc_p[p][2] = 0.0f; }

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    const float* bias_row = pair_bias + row * N;

    for (int64_t j = 0; j < N; ++j) {
        int64_t j_bh = bh_n + j;
        const float* ks_ptr = k_s + j_bh * C;
        float dot_s = 0.0f;
        for (int32_t c = 0; c < C; ++c) dot_s += qs_loc[c] * ks_ptr[c];

        const float* Rj = R + (b * N + j) * 9;
        const float* tj = t + (b * N + j) * 3;
        float jr00 = Rj[0], jr01 = Rj[1], jr02 = Rj[2];
        float jr10 = Rj[3], jr11 = Rj[4], jr12 = Rj[5];
        float jr20 = Rj[6], jr21 = Rj[7], jr22 = Rj[8];
        float tjx = tj[0], tjy = tj[1], tjz = tj[2];

        const float* kp_ptr = k_p + j_bh * P_qk * 3;
        float dist_sq = 0.0f;
        for (int32_t p = 0; p < P_qk; ++p) {
            float px = kp_ptr[p * 3 + 0], py = kp_ptr[p * 3 + 1], pz = kp_ptr[p * 3 + 2];
            float gx = jr00 * px + jr01 * py + jr02 * pz + tjx;
            float gy = jr10 * px + jr11 * py + jr12 * pz + tjy;
            float gz = jr20 * px + jr21 * py + jr22 * pz + tjz;
            float dx = qp_glob[p][0] - gx;
            float dy = qp_glob[p][1] - gy;
            float dz = qp_glob[p][2] - gz;
            dist_sq += dx * dx + dy * dy + dz * dz;
        }

        float logit = w_L * (dot_s + bias_row[j] - half_gamma * dist_sq);
        float m_new = fmaxf(m_prev, logit);
        float rescale = (l_prev == 0.0f) ? 0.0f : expf(m_prev - m_new);
        float prob = expf(logit - m_new);
        l_prev = l_prev * rescale + prob;
        m_prev = m_new;

        const float* vs_ptr = v_s + j_bh * C;
        for (int32_t c = 0; c < C; ++c) acc_s[c] = acc_s[c] * rescale + prob * vs_ptr[c];

        const float* vp_ptr = v_p + j_bh * P_v * 3;
        for (int32_t p = 0; p < P_v; ++p) {
            float px = vp_ptr[p * 3 + 0], py = vp_ptr[p * 3 + 1], pz = vp_ptr[p * 3 + 2];
            float gx = jr00 * px + jr01 * py + jr02 * pz + tjx;
            float gy = jr10 * px + jr11 * py + jr12 * pz + tjy;
            float gz = jr20 * px + jr21 * py + jr22 * pz + tjz;
            acc_p[p][0] = acc_p[p][0] * rescale + prob * gx;
            acc_p[p][1] = acc_p[p][1] * rescale + prob * gy;
            acc_p[p][2] = acc_p[p][2] * rescale + prob * gz;
        }
    }

    float inv_l = 1.0f / l_prev;
    float* os_ptr = out_s + row * C;
    for (int32_t c = 0; c < C; ++c) os_ptr[c] = acc_s[c] * inv_l;

    float* op_ptr = out_p + row * P_v * 3;
    float* on_ptr = out_p_norm + row * P_v;
    for (int32_t p = 0; p < P_v; ++p) {
        float dx = acc_p[p][0] * inv_l - tix;
        float dy = acc_p[p][1] * inv_l - tiy;
        float dz = acc_p[p][2] * inv_l - tiz;
        // R_i^T * (P_glob - t_i)
        float lx = r00 * dx + r10 * dy + r20 * dz;
        float ly = r01 * dx + r11 * dy + r21 * dz;
        float lz = r02 * dx + r12 * dy + r22 * dz;
        op_ptr[p * 3 + 0] = lx;
        op_ptr[p * 3 + 1] = ly;
        op_ptr[p * 3 + 2] = lz;
        on_ptr[p] = sqrtf(lx * lx + ly * ly + lz * lz + 1e-8f);
    }
}
