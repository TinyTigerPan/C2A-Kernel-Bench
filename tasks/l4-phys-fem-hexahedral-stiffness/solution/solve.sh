#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t B_E = 8;
constexpr int32_t MAX_PQ = 6;
constexpr int32_t MAX_SL = B_E * MAX_PQ * MAX_PQ * MAX_PQ; // 1728 floats = 6912 B
constexpr int32_t MAX_2D = B_E * MAX_PQ * MAX_PQ;          // 288 floats = 1152 B
constexpr int32_t MAX_QRAW = MAX_SL * 6;                   // 10368 floats = 41472 B

class FemHexStiffnessOp {
public:
    __aicore__ inline void Init(
        GM_ADDR u_elem, GM_ADDR B_1d, GM_ADDR D_1d, GM_ADDR q_data, GM_ADDR v_elem,
        int32_t E_, int32_t P_, int32_t Q_) {
        E = E_; P = P_; Q = Q_;
        P3 = P * P * P;
        Q3 = Q * Q * Q;
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u_elem), static_cast<uint64_t>(E) * P3);
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(B_1d), static_cast<uint64_t>(Q) * P);
        dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(D_1d), static_cast<uint64_t>(Q) * P);
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_data), static_cast<uint64_t>(E) * Q3 * 6);
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_elem), static_cast<uint64_t>(E) * P3);

        pipe.InitBuffer(qRawBuf, MAX_QRAW * sizeof(float));
        pipe.InitBuffer(uRawBuf, MAX_SL * sizeof(float));
        pipe.InitBuffer(vOutBuf, MAX_SL * sizeof(float));
        pipe.InitBuffer(buf0, MAX_SL * sizeof(float));
        pipe.InitBuffer(buf1, MAX_SL * sizeof(float));
        pipe.InitBuffer(buf2, MAX_SL * sizeof(float));
        pipe.InitBuffer(buf3, MAX_SL * sizeof(float));
        pipe.InitBuffer(buf4, MAX_SL * sizeof(float));
        pipe.InitBuffer(buf5, MAX_SL * sizeof(float));
        pipe.InitBuffer(gTmpBuf, MAX_SL * sizeof(float));
        pipe.InitBuffer(tmpBuf, MAX_SL * sizeof(float));
        pipe.InitBuffer(sl0Buf, MAX_2D * sizeof(float));
        pipe.InitBuffer(sl1Buf, MAX_2D * sizeof(float));
        pipe.InitBuffer(sl2Buf, MAX_2D * sizeof(float));
        pipe.InitBuffer(bdBuf, 64 * sizeof(float)); // holds B (36) + D (36) -> wait make 128

        pipe.InitBuffer(offU0Buf, MAX_2D * sizeof(uint32_t));
        pipe.InitBuffer(offR1Buf, MAX_2D * sizeof(uint32_t));
        pipe.InitBuffer(offR2Buf, MAX_2D * sizeof(uint32_t));
        pipe.InitBuffer(offG0Buf, MAX_SL * sizeof(uint32_t));
        pipe.InitBuffer(offB1Buf, MAX_2D * sizeof(uint32_t));
        pipe.InitBuffer(offB2Buf, MAX_2D * sizeof(uint32_t));
        pipe.InitBuffer(offOutBuf, MAX_SL * sizeof(uint32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        if (coreIdx * B_E >= E) return;

        // Load B_1d and D_1d into scalar arrays via UB
        LocalTensor<float> bdUb = bdBuf.Get<float>();
        DataCopyExtParams cpBD{1, static_cast<uint32_t>(Q * P * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padZero{false, 0, 0, 0.0f};
        float B_s[36], D_s[36];
        DataCopyPad(bdUb, bGm, cpBD, padZero);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < Q * P; ++i) B_s[i] = bdUb.GetValue(i);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(bdUb, dGm, cpBD, padZero);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < Q * P; ++i) D_s[i] = bdUb.GetValue(i);

        // Precompute Gather byte-offset tables once per core
        LocalTensor<uint32_t> offU0 = offU0Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offR1 = offR1Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offR2 = offR2Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offG0 = offG0Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offB1 = offB1Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offB2 = offB2Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offOut = offOutBuf.Get<uint32_t>();

        int32_t nPP = B_E * P * P;
        int32_t nQP = Q * B_E * P;
        int32_t nQQ = Q * Q * B_E;
        int32_t nQ3 = Q3 * B_E;
        int32_t nP3 = P3 * B_E;

        for (int32_t idx = 0; idx < nPP; ++idx) {
            offU0.SetValue(idx, static_cast<uint32_t>(idx * P * 4));
        }
        for (int32_t idx = 0; idx < nQP; ++idx) {
            offR1.SetValue(idx, static_cast<uint32_t>(idx * P * 4));
        }
        for (int32_t idx = 0; idx < nQQ; ++idx) {
            offR2.SetValue(idx, static_cast<uint32_t>(idx * P * 4));
        }
        for (int32_t i = 0; i < Q; ++i) {
            for (int32_t j = 0; j < Q; ++j) {
                for (int32_t k = 0; k < Q; ++k) {
                    int32_t ijk = (i * Q + j) * Q + k;
                    for (int32_t e = 0; e < B_E; ++e) {
                        int32_t dst = ijk * B_E + e;
                        int32_t src = (e * Q3 + ijk) * 6;
                        offG0.SetValue(dst, static_cast<uint32_t>(src * 4));
                    }
                }
            }
        }
        for (int32_t k = 0; k < Q; ++k) {
            for (int32_t e = 0; e < B_E; ++e) {
                for (int32_t a = 0; a < P; ++a) {
                    int32_t dst = (k * B_E + e) * P + a;
                    int32_t src = ((a * Q * Q) + k) * B_E + e;
                    offB1.SetValue(dst, static_cast<uint32_t>(src * 4));
                }
            }
        }
        for (int32_t e = 0; e < B_E; ++e) {
            for (int32_t a = 0; a < P; ++a) {
                for (int32_t b = 0; b < P; ++b) {
                    int32_t dst = (e * P + a) * P + b;
                    int32_t src = ((b * Q * B_E) + e) * P + a;
                    offB2.SetValue(dst, static_cast<uint32_t>(src * 4));
                }
            }
        }
        for (int32_t e = 0; e < B_E; ++e) {
            for (int32_t a = 0; a < P; ++a) {
                for (int32_t b = 0; b < P; ++b) {
                    for (int32_t c = 0; c < P; ++c) {
                        int32_t dst = ((e * P + a) * P + b) * P + c;
                        int32_t src = ((c * B_E + e) * P + a) * P + b;
                        offOut.SetValue(dst, static_cast<uint32_t>(src * 4));
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> qRaw = qRawBuf.Get<float>();
        LocalTensor<float> uRaw = uRawBuf.Get<float>();
        LocalTensor<float> vOut = vOutBuf.Get<float>();
        LocalTensor<float> b0 = buf0.Get<float>();
        LocalTensor<float> b1 = buf1.Get<float>();
        LocalTensor<float> b2 = buf2.Get<float>();
        LocalTensor<float> b3 = buf3.Get<float>();
        LocalTensor<float> b4 = buf4.Get<float>();
        LocalTensor<float> b5 = buf5.Get<float>();
        LocalTensor<float> gTmp = gTmpBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> sl0 = sl0Buf.Get<float>();
        LocalTensor<float> sl1 = sl1Buf.Get<float>();
        LocalTensor<float> sl2 = sl2Buf.Get<float>();

        for (int32_t eBase = coreIdx * B_E; eBase < E; eBase += coreNum * B_E) {
            int32_t curE = E - eBase;
            if (curE > B_E) curE = B_E;

            DataCopyExtParams cpU{1, static_cast<uint32_t>(curE * P3 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams cpQ{1, static_cast<uint32_t>(curE * Q3 * 6 * sizeof(float)), 0, 0, 0};
            DataCopyPad(uRaw, uGm[static_cast<uint64_t>(eBase) * P3], cpU, padZero);
            DataCopyPad(qRaw, qGm[static_cast<uint64_t>(eBase) * Q3 * 6], cpQ, padZero);
            PipeBarrier<PIPE_ALL>();

            // 1. Forward axis 2 (c -> k): b0=uB[k,e,a,b], b1=uD[k,e,a,b]
            Duplicate(b0, 0.0f, Q * nPP);
            Duplicate(b1, 0.0f, Q * nPP);
            PipeBarrier<PIPE_V>();
            for (int32_t c = 0; c < P; ++c) {
                Gather(sl0, uRaw, offU0, static_cast<uint32_t>(c * 4), nPP);
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < Q; ++k) {
                    Axpy(b0[k * nPP], sl0, B_s[k * P + c], nPP);
                    Axpy(b1[k * nPP], sl0, D_s[k * P + c], nPP);
                }
                PipeBarrier<PIPE_V>();
            }

            // 2. Forward axis 1 (b -> j): b3=uBB[j,k,e,a], b4=uDB[j,k,e,a], b5=uBD[j,k,e,a]
            Duplicate(b3, 0.0f, Q * nQP);
            Duplicate(b4, 0.0f, Q * nQP);
            Duplicate(b5, 0.0f, Q * nQP);
            PipeBarrier<PIPE_V>();
            for (int32_t b = 0; b < P; ++b) {
                Gather(sl0, b0, offR1, static_cast<uint32_t>(b * 4), nQP);
                Gather(sl1, b1, offR1, static_cast<uint32_t>(b * 4), nQP);
                PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < Q; ++j) {
                    float bj = B_s[j * P + b];
                    float dj = D_s[j * P + b];
                    Axpy(b3[j * nQP], sl0, bj, nQP);
                    Axpy(b4[j * nQP], sl0, dj, nQP);
                    Axpy(b5[j * nQP], sl1, bj, nQP);
                }
                PipeBarrier<PIPE_V>();
            }

            // 3. Forward axis 0 (a -> i): b0=du_dr, b1=du_ds, b2=du_dt in [i,j,k,e]
            Duplicate(b0, 0.0f, nQ3);
            Duplicate(b1, 0.0f, nQ3);
            Duplicate(b2, 0.0f, nQ3);
            PipeBarrier<PIPE_V>();
            for (int32_t a = 0; a < P; ++a) {
                Gather(sl0, b3, offR2, static_cast<uint32_t>(a * 4), nQQ);
                Gather(sl1, b4, offR2, static_cast<uint32_t>(a * 4), nQQ);
                Gather(sl2, b5, offR2, static_cast<uint32_t>(a * 4), nQQ);
                PipeBarrier<PIPE_V>();
                for (int32_t i = 0; i < Q; ++i) {
                    float bi = B_s[i * P + a];
                    float di = D_s[i * P + a];
                    Axpy(b0[i * nQQ], sl0, di, nQQ);
                    Axpy(b1[i * nQQ], sl1, bi, nQQ);
                    Axpy(b2[i * nQQ], sl2, bi, nQQ);
                }
                PipeBarrier<PIPE_V>();
            }

            // 4. Symmetric 3x3 quadrature action -> b3=f_r, b4=f_s, b5=f_t in [i,j,k,e]
            // g00
            Gather(gTmp, qRaw, offG0, 0, nQ3);
            PipeBarrier<PIPE_V>();
            Mul(b3, gTmp, b0, nQ3);
            // g01
            Gather(gTmp, qRaw, offG0, 4, nQ3);
            PipeBarrier<PIPE_V>();
            Mul(tmp, gTmp, b1, nQ3);
            PipeBarrier<PIPE_V>();
            Add(b3, b3, tmp, nQ3);
            Mul(b4, gTmp, b0, nQ3);
            // g02
            Gather(gTmp, qRaw, offG0, 8, nQ3);
            PipeBarrier<PIPE_V>();
            Mul(tmp, gTmp, b2, nQ3);
            PipeBarrier<PIPE_V>();
            Add(b3, b3, tmp, nQ3);
            Mul(b5, gTmp, b0, nQ3);
            // g11
            Gather(gTmp, qRaw, offG0, 12, nQ3);
            PipeBarrier<PIPE_V>();
            Mul(tmp, gTmp, b1, nQ3);
            PipeBarrier<PIPE_V>();
            Add(b4, b4, tmp, nQ3);
            // g12
            Gather(gTmp, qRaw, offG0, 16, nQ3);
            PipeBarrier<PIPE_V>();
            Mul(tmp, gTmp, b2, nQ3);
            PipeBarrier<PIPE_V>();
            Add(b4, b4, tmp, nQ3);
            Mul(tmp, gTmp, b1, nQ3);
            PipeBarrier<PIPE_V>();
            Add(b5, b5, tmp, nQ3);
            // g22
            Gather(gTmp, qRaw, offG0, 20, nQ3);
            PipeBarrier<PIPE_V>();
            Mul(tmp, gTmp, b2, nQ3);
            PipeBarrier<PIPE_V>();
            Add(b5, b5, tmp, nQ3);
            PipeBarrier<PIPE_V>();

            // 5. Transpose axis 0 (i -> a): b0=t0, b1=t1, b2=t2 in [a,j,k,e]
            Duplicate(b0, 0.0f, P * nQQ);
            Duplicate(b1, 0.0f, P * nQQ);
            Duplicate(b2, 0.0f, P * nQQ);
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < Q; ++i) {
                for (int32_t a = 0; a < P; ++a) {
                    float bi = B_s[i * P + a];
                    float di = D_s[i * P + a];
                    Axpy(b0[a * nQQ], b3[i * nQQ], di, nQQ);
                    Axpy(b1[a * nQQ], b4[i * nQQ], bi, nQQ);
                    Axpy(b2[a * nQQ], b5[i * nQQ], bi, nQQ);
                }
                PipeBarrier<PIPE_V>();
            }

            // 6. Transpose axis 1 (j -> b): b3=sB, b4=sD in [b,k,e,a]
            Duplicate(b3, 0.0f, P * nQP);
            Duplicate(b4, 0.0f, P * nQP);
            PipeBarrier<PIPE_V>();
            uint32_t jByteStride = static_cast<uint32_t>(Q * B_E * 4);
            for (int32_t j = 0; j < Q; ++j) {
                uint32_t baseB = static_cast<uint32_t>(j) * jByteStride;
                Gather(sl0, b0, offB1, baseB, nQP);
                Gather(sl1, b1, offB1, baseB, nQP);
                Gather(sl2, b2, offB1, baseB, nQP);
                PipeBarrier<PIPE_V>();
                for (int32_t b = 0; b < P; ++b) {
                    float bj = B_s[j * P + b];
                    float dj = D_s[j * P + b];
                    Axpy(b3[b * nQP], sl0, bj, nQP);
                    Axpy(b3[b * nQP], sl1, dj, nQP);
                    Axpy(b4[b * nQP], sl2, bj, nQP);
                }
                PipeBarrier<PIPE_V>();
            }

            // 7. Transpose axis 2 (k -> c): b0=v_rot in [c,e,a,b]
            Duplicate(b0, 0.0f, nP3);
            PipeBarrier<PIPE_V>();
            uint32_t kByteStride = static_cast<uint32_t>(B_E * P * 4);
            for (int32_t k = 0; k < Q; ++k) {
                uint32_t baseB = static_cast<uint32_t>(k) * kByteStride;
                Gather(sl0, b3, offB2, baseB, nPP);
                Gather(sl1, b4, offB2, baseB, nPP);
                PipeBarrier<PIPE_V>();
                for (int32_t c = 0; c < P; ++c) {
                    Axpy(b0[c * nPP], sl0, B_s[k * P + c], nPP);
                    Axpy(b0[c * nPP], sl1, D_s[k * P + c], nPP);
                }
                PipeBarrier<PIPE_V>();
            }

            // 8. Final Gather [c,e,a,b] -> vOut[e,a,b,c]
            Gather(vOut, b0, offOut, 0, nP3);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(vGm[static_cast<uint64_t>(eBase) * P3], vOut, cpU);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> uGm, bGm, dGm, qGm, vGm;
    TBuf<TPosition::VECCALC> qRawBuf, uRawBuf, vOutBuf;
    TBuf<TPosition::VECCALC> buf0, buf1, buf2, buf3, buf4, buf5;
    TBuf<TPosition::VECCALC> gTmpBuf, tmpBuf, sl0Buf, sl1Buf, sl2Buf, bdBuf;
    TBuf<TPosition::VECCALC> offU0Buf, offR1Buf, offR2Buf, offG0Buf, offB1Buf, offB2Buf, offOutBuf;
    int32_t E, P, Q, P3, Q3;
};

extern "C" __global__ __aicore__ void fem_hexahedral_stiffness_kernel(
    GM_ADDR u_elem, GM_ADDR B_1d, GM_ADDR D_1d, GM_ADDR q_data, GM_ADDR v_elem,
    int32_t E, int32_t P, int32_t Q) {
    FemHexStiffnessOp op;
    op.Init(u_elem, B_1d, D_1d, q_data, v_elem, E, P, Q);
    op.Process();
}

void launch_fem_hexahedral_stiffness(
    uint32_t blockDim, void* stream,
    void* u_elem, void* B_1d, void* D_1d, void* q_data, void* v_elem,
    int32_t E, int32_t P, int32_t Q) {
    fem_hexahedral_stiffness_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(u_elem), reinterpret_cast<uint8_t*>(B_1d),
        reinterpret_cast<uint8_t*>(D_1d), reinterpret_cast<uint8_t*>(q_data),
        reinterpret_cast<uint8_t*>(v_elem), E, P, Q);
}

EOF

cat <<'EOF' > /workspace/csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_fem_hexahedral_stiffness(
    uint32_t blockDim, void* stream,
    void* u_elem, void* B_1d, void* D_1d, void* q_data, void* v_elem,
    int32_t E, int32_t P, int32_t Q);

torch::Tensor fem_hexahedral_stiffness_op(
    torch::Tensor u_elem,
    torch::Tensor B_1d,
    torch::Tensor D_1d,
    torch::Tensor q_data) {
    int32_t E = static_cast<int32_t>(u_elem.size(0));
    int32_t P = static_cast<int32_t>(u_elem.size(1));
    int32_t Q = static_cast<int32_t>(B_1d.size(0));
    auto opts = u_elem.options().dtype(torch::kFloat32);
    auto v_elem = torch::empty({E, P, P, P}, opts);
    if (E == 0 || P == 0 || Q == 0) return v_elem;
    auto u_c = u_elem.contiguous();
    auto b_c = B_1d.contiguous();
    auto d_c = D_1d.contiguous();
    auto q_c = q_data.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(E, 40));
    launch_fem_hexahedral_stiffness(
        blockDim, stream,
        u_c.data_ptr(), b_c.data_ptr(), d_c.data_ptr(), q_c.data_ptr(), v_elem.data_ptr(),
        E, P, Q);
    return v_elem;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fem_hexahedral_stiffness", &fem_hexahedral_stiffness_op, "3D Hexahedral Spectral Element Matrix-Free Stiffness Ascend C");
}

EOF

cat <<'EOF' > /workspace/solution.py
import torch
import c2a_ext

def fem_hexahedral_stiffness(
    u_elem: torch.Tensor,
    B_1d: torch.Tensor,
    D_1d: torch.Tensor,
    q_data: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.fem_hexahedral_stiffness(u_elem, B_1d, D_1d, q_data)
EOF

cd /workspace
bash build.sh
