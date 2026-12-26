#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_Q = 512;         // up to 512 quads per tile
constexpr int32_t MAX_T = MAX_Q * 4;   // 2048 floats = 8 KB

class Quantum2QGateOp {
public:
    __aicore__ inline void Init(
        GM_ADDR sv_re, GM_ADDR sv_im, GM_ADDR gate_re, GM_ADDR gate_im,
        GM_ADDR out_re, GM_ADDR out_im,
        int64_t N_, int32_t t0_, int32_t t1_, int64_t ctrl_) {
        N = N_; target0 = t0_; target1 = t1_; ctrlMask = ctrl_;
        srGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sv_re), static_cast<uint64_t>(N));
        siGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sv_im), static_cast<uint64_t>(N));
        grGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_re), 16);
        giGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_im), 16);
        orGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_re), static_cast<uint64_t>(N));
        oiGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_im), static_cast<uint64_t>(N));

        pipe.InitBuffer(gateBuf, 32 * sizeof(float));
        // 4 contiguous lanes (each MAX_Q floats) packed adjacently in inRe[4*MAX_Q], inIm[4*MAX_Q], outRe[4*MAX_Q], outIm[4*MAX_Q]
        pipe.InitBuffer(inReBuf, MAX_T * sizeof(float));
        pipe.InitBuffer(inImBuf, MAX_T * sizeof(float));
        pipe.InitBuffer(outReBuf, MAX_T * sizeof(float));
        pipe.InitBuffer(outImBuf, MAX_T * sizeof(float));
        pipe.InitBuffer(rawReBuf, MAX_T * sizeof(float));
        pipe.InitBuffer(rawImBuf, MAX_T * sizeof(float));
        pipe.InitBuffer(maskBuf, MAX_Q * sizeof(float));
        pipe.InitBuffer(invMaskBuf, MAX_Q * sizeof(float));
        pipe.InitBuffer(tmpBuf, MAX_Q * sizeof(float));

        pipe.InitBuffer(off0Buf, MAX_Q * sizeof(uint32_t));
        pipe.InitBuffer(off1Buf, MAX_Q * sizeof(uint32_t));
        pipe.InitBuffer(off2Buf, MAX_Q * sizeof(uint32_t));
        pipe.InitBuffer(off3Buf, MAX_Q * sizeof(uint32_t));
        pipe.InitBuffer(offMergeBuf, MAX_T * sizeof(uint32_t));
    }

    __aicore__ inline void ApplyMatvec4x4(
        LocalTensor<float>& inRe, LocalTensor<float>& inIm,
        LocalTensor<float>& outRe, LocalTensor<float>& outIm,
        const float gr[16], const float gi[16], int32_t qLen) {
        for (int32_t r = 0; r < 4; ++r) {
            int32_t rOff = r * qLen;
            Muls(outRe[rOff], inRe[0], gr[r * 4 + 0], qLen);
            Muls(outIm[rOff], inIm[0], gr[r * 4 + 0], qLen);
            PipeBarrier<PIPE_V>();
            Axpy(outRe[rOff], inIm[0], -gi[r * 4 + 0], qLen);
            Axpy(outIm[rOff], inRe[0],  gi[r * 4 + 0], qLen);
            for (int32_t c = 1; c < 4; ++c) {
                int32_t cOff = c * qLen;
                Axpy(outRe[rOff], inRe[cOff],  gr[r * 4 + c], qLen);
                Axpy(outRe[rOff], inIm[cOff], -gi[r * 4 + c], qLen);
                Axpy(outIm[rOff], inIm[cOff],  gr[r * 4 + c], qLen);
                Axpy(outIm[rOff], inRe[cOff],  gi[r * 4 + c], qLen);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BlendMask(
        LocalTensor<float>& inRe, LocalTensor<float>& inIm,
        LocalTensor<float>& outRe, LocalTensor<float>& outIm,
        LocalTensor<float>& mask, LocalTensor<float>& invMask,
        LocalTensor<float>& tmp, int32_t qLen) {
        for (int32_t r = 0; r < 4; ++r) {
            int32_t rOff = r * qLen;
            Mul(outRe[rOff], outRe[rOff], mask, qLen);
            Mul(tmp, inRe[rOff], invMask, qLen);
            PipeBarrier<PIPE_V>();
            Add(outRe[rOff], outRe[rOff], tmp, qLen);
            Mul(outIm[rOff], outIm[rOff], mask, qLen);
            Mul(tmp, inIm[rOff], invMask, qLen);
            PipeBarrier<PIPE_V>();
            Add(outIm[rOff], outIm[rOff], tmp, qLen);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Load 4x4 gate into scalar registers via UB
        LocalTensor<float> gUb = gateBuf.Get<float>();
        DataCopy(gUb, grGm, 16);
        PipeBarrier<PIPE_ALL>();
        float gr[16], gi[16];
        for (int32_t i = 0; i < 16; ++i) gr[i] = gUb.GetValue(i);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gUb, giGm, 16);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < 16; ++i) gi[i] = gUb.GetValue(i);
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> inRe = inReBuf.Get<float>();
        LocalTensor<float> inIm = inImBuf.Get<float>();
        LocalTensor<float> outRe = outReBuf.Get<float>();
        LocalTensor<float> outIm = outImBuf.Get<float>();
        LocalTensor<float> rawRe = rawReBuf.Get<float>();
        LocalTensor<float> rawIm = rawImBuf.Get<float>();
        LocalTensor<float> mask = maskBuf.Get<float>();
        LocalTensor<float> invMask = invMaskBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();

        int64_t m0 = 1LL << target0;
        int64_t m1 = 1LL << target1;

        // Tiny fallback for N < 32 (edge cases like n=2, 3, 4)
        if (N < 32) {
            if (coreIdx != 0) return;
            DataCopyExtParams cpAll{1, static_cast<uint32_t>(N * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};
            DataCopyPad(rawRe, srGm, cpAll, padZ);
            DataCopyPad(rawIm, siGm, cpAll, padZ);
            PipeBarrier<PIPE_ALL>();
            for (int64_t idx = 0; idx < N; ++idx) {
                outRe.SetValue(idx, rawRe.GetValue(idx));
                outIm.SetValue(idx, rawIm.GetValue(idx));
            }
            for (int64_t q = 0; q < (N >> 2); ++q) {
                int64_t lo0 = m0 - 1;
                int64_t t = ((q & ~lo0) << 1) | (q & lo0);
                int64_t lo1 = m1 - 1;
                int64_t base = ((t & ~lo1) << 1) | (t & lo1);
                if ((base & ctrlMask) != ctrlMask) continue;
                int64_t ids[4] = {base, base | m0, base | m1, base | m0 | m1};
                float rv[4], iv[4];
                for (int c = 0; c < 4; ++c) { rv[c] = rawRe.GetValue(ids[c]); iv[c] = rawIm.GetValue(ids[c]); }
                for (int r = 0; r < 4; ++r) {
                    float orv = 0.0f, oiv = 0.0f;
                    for (int c = 0; c < 4; ++c) {
                        orv += gr[r*4+c]*rv[c] - gi[r*4+c]*iv[c];
                        oiv += gr[r*4+c]*iv[c] + gi[r*4+c]*rv[c];
                    }
                    outRe.SetValue(ids[r], orv);
                    outIm.SetValue(ids[r], oiv);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(orGm, outRe, cpAll);
            DataCopyPad(oiGm, outIm, cpAll);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        // Case A: target0 >= 3 -> L0 = (1 << target0) >= 8 floats (32-byte aligned contiguous bursts!)
        if (target0 >= 3) {
            int64_t L0 = m0;
            int32_t tile = (L0 < MAX_Q) ? static_cast<int32_t>(L0) : MAX_Q;
            int64_t chunksPerL0 = L0 / tile;
            int64_t L1 = 1LL << (target1 - target0 - 1);
            int64_t totalTasks = (N >> 2) / tile;
            int64_t lowCtrl = ctrlMask & (L0 - 1);
            int64_t highCtrl = ctrlMask & ~(L0 - 1);

            for (int64_t tk = coreIdx; tk < totalTasks; tk += coreNum) {
                int64_t subOff = (tk % chunksPerL0) * tile;
                int64_t blk = tk / chunksPerL0;
                int64_t b1 = blk & (L1 - 1);
                int64_t b2 = blk >> (target1 - target0 - 1);
                int64_t base0 = (b2 << (target1 + 1)) | (b1 << (target0 + 1)) | subOff;
                int64_t p0 = base0, p1 = base0 | m0, p2 = base0 | m1, p3 = base0 | m0 | m1;

                DataCopy(inRe[0 * tile], srGm[p0], tile);
                DataCopy(inRe[1 * tile], srGm[p1], tile);
                DataCopy(inRe[2 * tile], srGm[p2], tile);
                DataCopy(inRe[3 * tile], srGm[p3], tile);
                DataCopy(inIm[0 * tile], siGm[p0], tile);
                DataCopy(inIm[1 * tile], siGm[p1], tile);
                DataCopy(inIm[2 * tile], siGm[p2], tile);
                DataCopy(inIm[3 * tile], siGm[p3], tile);
                PipeBarrier<PIPE_ALL>();

                if ((base0 & highCtrl) != highCtrl) {
                    DataCopy(orGm[p0], inRe[0 * tile], tile);
                    DataCopy(orGm[p1], inRe[1 * tile], tile);
                    DataCopy(orGm[p2], inRe[2 * tile], tile);
                    DataCopy(orGm[p3], inRe[3 * tile], tile);
                    DataCopy(oiGm[p0], inIm[0 * tile], tile);
                    DataCopy(oiGm[p1], inIm[1 * tile], tile);
                    DataCopy(oiGm[p2], inIm[2 * tile], tile);
                    DataCopy(oiGm[p3], inIm[3 * tile], tile);
                    PipeBarrier<PIPE_ALL>();
                    continue;
                }

                ApplyMatvec4x4(inRe, inIm, outRe, outIm, gr, gi, tile);

                if (lowCtrl != 0) {
                    for (int32_t t = 0; t < tile; ++t) {
                        float mf = (((subOff + t) & lowCtrl) == lowCtrl) ? 1.0f : 0.0f;
                        mask.SetValue(t, mf);
                        invMask.SetValue(t, 1.0f - mf);
                    }
                    PipeBarrier<PIPE_ALL>();
                    BlendMask(inRe, inIm, outRe, outIm, mask, invMask, tmp, tile);
                }

                PipeBarrier<PIPE_ALL>();
                DataCopy(orGm[p0], outRe[0 * tile], tile);
                DataCopy(orGm[p1], outRe[1 * tile], tile);
                DataCopy(orGm[p2], outRe[2 * tile], tile);
                DataCopy(orGm[p3], outRe[3 * tile], tile);
                DataCopy(oiGm[p0], outIm[0 * tile], tile);
                DataCopy(oiGm[p1], outIm[1 * tile], tile);
                DataCopy(oiGm[p2], outIm[2 * tile], tile);
                DataCopy(oiGm[p3], outIm[3 * tile], tile);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        // Case B: target0 < 3 && target1 >= 4 -> m1 >= 16, HALF_TILE = min(m1, 1024), qLen = HALF_TILE/2 >= 8
        if (target1 >= 4) {
            int32_t halfTile = (m1 < 1024) ? static_cast<int32_t>(m1) : 1024;
            int32_t qLen = halfTile >> 1;
            int64_t chunksPerSeg = m1 / halfTile;
            int64_t totalTasks = (N >> 1) / halfTile;
            int64_t lowCtrl = ctrlMask & (m1 - 1);
            int64_t highCtrl = ctrlMask & ~(m1 - 1);

            LocalTensor<uint32_t> offE = off0Buf.Get<uint32_t>();
            LocalTensor<uint32_t> offO = off1Buf.Get<uint32_t>();
            LocalTensor<uint32_t> offM = offMergeBuf.Get<uint32_t>();
            int32_t lo0 = static_cast<int32_t>(m0 - 1);
            for (int32_t q = 0; q < qLen; ++q) {
                int32_t eIdx = ((q & ~lo0) << 1) | (q & lo0);
                int32_t oIdx = eIdx | static_cast<int32_t>(m0);
                offE.SetValue(q, static_cast<uint32_t>(eIdx * 4));
                offO.SetValue(q, static_cast<uint32_t>(oIdx * 4));
                offM.SetValue(eIdx, static_cast<uint32_t>(q * 4));
                offM.SetValue(oIdx, static_cast<uint32_t>((qLen + q) * 4));
            }
            PipeBarrier<PIPE_ALL>();

            for (int64_t tk = coreIdx; tk < totalTasks; tk += coreNum) {
                int64_t subOff = (tk % chunksPerSeg) * halfTile;
                int64_t b2 = tk / chunksPerSeg;
                int64_t base0 = (b2 << (target1 + 1)) | subOff;
                int64_t base1 = base0 | m1;

                DataCopy(rawRe[0], srGm[base0], halfTile);
                DataCopy(rawRe[halfTile], srGm[base1], halfTile);
                DataCopy(rawIm[0], siGm[base0], halfTile);
                DataCopy(rawIm[halfTile], siGm[base1], halfTile);
                PipeBarrier<PIPE_ALL>();

                if ((base0 & highCtrl) != highCtrl) {
                    DataCopy(orGm[base0], rawRe[0], halfTile);
                    DataCopy(orGm[base1], rawRe[halfTile], halfTile);
                    DataCopy(oiGm[base0], rawIm[0], halfTile);
                    DataCopy(oiGm[base1], rawIm[halfTile], halfTile);
                    PipeBarrier<PIPE_ALL>();
                    continue;
                }

                Gather(inRe[0 * qLen], rawRe[0], offE, 0, qLen);
                Gather(inRe[1 * qLen], rawRe[0], offO, 0, qLen);
                Gather(inRe[2 * qLen], rawRe[halfTile], offE, 0, qLen);
                Gather(inRe[3 * qLen], rawRe[halfTile], offO, 0, qLen);
                Gather(inIm[0 * qLen], rawIm[0], offE, 0, qLen);
                Gather(inIm[1 * qLen], rawIm[0], offO, 0, qLen);
                Gather(inIm[2 * qLen], rawIm[halfTile], offE, 0, qLen);
                Gather(inIm[3 * qLen], rawIm[halfTile], offO, 0, qLen);
                PipeBarrier<PIPE_V>();

                ApplyMatvec4x4(inRe, inIm, outRe, outIm, gr, gi, qLen);

                if (lowCtrl != 0) {
                    for (int32_t q = 0; q < qLen; ++q) {
                        int64_t eIdx = subOff + (((q & ~lo0) << 1) | (q & lo0));
                        float mf = ((eIdx & lowCtrl) == lowCtrl) ? 1.0f : 0.0f;
                        mask.SetValue(q, mf);
                        invMask.SetValue(q, 1.0f - mf);
                    }
                    PipeBarrier<PIPE_ALL>();
                    BlendMask(inRe, inIm, outRe, outIm, mask, invMask, tmp, qLen);
                }

                // Re-interleave outRe[0..2*qLen] -> rawRe[0..halfTile], outRe[2*qLen..4*qLen] -> rawRe[halfTile..2*halfTile]
                Gather(rawRe[0], outRe[0], offM, 0, halfTile);
                Gather(rawRe[halfTile], outRe[2 * qLen], offM, 0, halfTile);
                Gather(rawIm[0], outIm[0], offM, 0, halfTile);
                Gather(rawIm[halfTile], outIm[2 * qLen], offM, 0, halfTile);
                PipeBarrier<PIPE_ALL>();

                DataCopy(orGm[base0], rawRe[0], halfTile);
                DataCopy(orGm[base1], rawRe[halfTile], halfTile);
                DataCopy(oiGm[base0], rawIm[0], halfTile);
                DataCopy(oiGm[base1], rawIm[halfTile], halfTile);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        // Case C: target0 < 3 && target1 <= 3 (all 4 lanes inside 16-element aligned window; N >= 32)
        int32_t tile = (N < MAX_T) ? static_cast<int32_t>(N) : MAX_T;
        int32_t qLen = tile >> 2;
        int64_t totalTasks = N / tile;
        int64_t lowCtrl = ctrlMask & (tile - 1);
        int64_t highCtrl = ctrlMask & ~(static_cast<int64_t>(tile) - 1);

        LocalTensor<uint32_t> off0 = off0Buf.Get<uint32_t>();
        LocalTensor<uint32_t> off1 = off1Buf.Get<uint32_t>();
        LocalTensor<uint32_t> off2 = off2Buf.Get<uint32_t>();
        LocalTensor<uint32_t> off3 = off3Buf.Get<uint32_t>();
        LocalTensor<uint32_t> offM = offMergeBuf.Get<uint32_t>();
        int32_t lo0 = static_cast<int32_t>(m0 - 1);
        int32_t lo1 = static_cast<int32_t>(m1 - 1);
        for (int32_t q = 0; q < qLen; ++q) {
            int32_t t = ((q & ~lo0) << 1) | (q & lo0);
            int32_t b = ((t & ~lo1) << 1) | (t & lo1);
            int32_t i0 = b, i1 = b | static_cast<int32_t>(m0);
            int32_t i2 = b | static_cast<int32_t>(m1), i3 = i1 | static_cast<int32_t>(m1);
            off0.SetValue(q, static_cast<uint32_t>(i0 * 4));
            off1.SetValue(q, static_cast<uint32_t>(i1 * 4));
            off2.SetValue(q, static_cast<uint32_t>(i2 * 4));
            off3.SetValue(q, static_cast<uint32_t>(i3 * 4));
            offM.SetValue(i0, static_cast<uint32_t>((0 * qLen + q) * 4));
            offM.SetValue(i1, static_cast<uint32_t>((1 * qLen + q) * 4));
            offM.SetValue(i2, static_cast<uint32_t>((2 * qLen + q) * 4));
            offM.SetValue(i3, static_cast<uint32_t>((3 * qLen + q) * 4));
        }
        if (lowCtrl != 0) {
            for (int32_t q = 0; q < qLen; ++q) {
                int32_t t = ((q & ~lo0) << 1) | (q & lo0);
                int32_t b = ((t & ~lo1) << 1) | (t & lo1);
                float mf = ((b & lowCtrl) == lowCtrl) ? 1.0f : 0.0f;
                mask.SetValue(q, mf);
                invMask.SetValue(q, 1.0f - mf);
            }
        }
        PipeBarrier<PIPE_ALL>();

        for (int64_t tk = coreIdx; tk < totalTasks; tk += coreNum) {
            int64_t base0 = tk * tile;
            DataCopy(rawRe, srGm[base0], tile);
            DataCopy(rawIm, siGm[base0], tile);
            PipeBarrier<PIPE_ALL>();

            if ((base0 & highCtrl) != highCtrl) {
                DataCopy(orGm[base0], rawRe, tile);
                DataCopy(oiGm[base0], rawIm, tile);
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            Gather(inRe[0 * qLen], rawRe, off0, 0, qLen);
            Gather(inRe[1 * qLen], rawRe, off1, 0, qLen);
            Gather(inRe[2 * qLen], rawRe, off2, 0, qLen);
            Gather(inRe[3 * qLen], rawRe, off3, 0, qLen);
            Gather(inIm[0 * qLen], rawIm, off0, 0, qLen);
            Gather(inIm[1 * qLen], rawIm, off1, 0, qLen);
            Gather(inIm[2 * qLen], rawIm, off2, 0, qLen);
            Gather(inIm[3 * qLen], rawIm, off3, 0, qLen);
            PipeBarrier<PIPE_V>();

            ApplyMatvec4x4(inRe, inIm, outRe, outIm, gr, gi, qLen);
            if (lowCtrl != 0) {
                BlendMask(inRe, inIm, outRe, outIm, mask, invMask, tmp, qLen);
            }

            Gather(rawRe, outRe, offM, 0, tile);
            Gather(rawIm, outIm, offM, 0, tile);
            PipeBarrier<PIPE_ALL>();

            DataCopy(orGm[base0], rawRe, tile);
            DataCopy(oiGm[base0], rawIm, tile);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> srGm, siGm, grGm, giGm, orGm, oiGm;
    TBuf<TPosition::VECCALC> gateBuf, inReBuf, inImBuf, outReBuf, outImBuf, rawReBuf, rawImBuf;
    TBuf<TPosition::VECCALC> maskBuf, invMaskBuf, tmpBuf;
    TBuf<TPosition::VECCALC> off0Buf, off1Buf, off2Buf, off3Buf, offMergeBuf;
    int64_t N, ctrlMask;
    int32_t target0, target1;
};

extern "C" __global__ __aicore__ void quantum_statevector_2q_gate_kernel(
    GM_ADDR sv_re, GM_ADDR sv_im, GM_ADDR gate_re, GM_ADDR gate_im,
    GM_ADDR out_re, GM_ADDR out_im,
    int64_t N, int32_t target0, int32_t target1, int64_t ctrl_mask) {
    Quantum2QGateOp op;
    op.Init(sv_re, sv_im, gate_re, gate_im, out_re, out_im, N, target0, target1, ctrl_mask);
    op.Process();
}

void launch_quantum_statevector_2q_gate(
    uint32_t blockDim, void* stream,
    void* sv_re, void* sv_im, void* gate_re, void* gate_im,
    void* out_re, void* out_im,
    int64_t N, int32_t target0, int32_t target1, int64_t ctrl_mask) {
    quantum_statevector_2q_gate_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(sv_re), reinterpret_cast<uint8_t*>(sv_im),
        reinterpret_cast<uint8_t*>(gate_re), reinterpret_cast<uint8_t*>(gate_im),
        reinterpret_cast<uint8_t*>(out_re), reinterpret_cast<uint8_t*>(out_im),
        N, target0, target1, ctrl_mask);
}

EOF

cat <<'EOF' > /workspace/csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_quantum_statevector_2q_gate(
    uint32_t blockDim, void* stream,
    void* sv_re, void* sv_im, void* gate_re, void* gate_im,
    void* out_re, void* out_im,
    int64_t N, int32_t target0, int32_t target1, int64_t ctrl_mask);

std::tuple<torch::Tensor, torch::Tensor> quantum_statevector_2q_gate_op(
    torch::Tensor sv_re,
    torch::Tensor sv_im,
    torch::Tensor gate_re,
    torch::Tensor gate_im,
    int64_t target0,
    int64_t target1,
    int64_t ctrl_mask) {
    int64_t N = sv_re.numel();
    auto opts = sv_re.options().dtype(torch::kFloat32);
    auto out_re = torch::empty_like(sv_re, opts);
    auto out_im = torch::empty_like(sv_im, opts);
    if (N < 4) return {out_re, out_im};
    auto sr_c = sv_re.contiguous();
    auto si_c = sv_im.contiguous();
    auto gr_c = gate_re.contiguous();
    auto gi_c = gate_im.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = (N < 32) ? 1u : static_cast<uint32_t>(std::min<int64_t>(N >> 5, 40));
    if (blockDim < 1u) blockDim = 1u;
    launch_quantum_statevector_2q_gate(
        blockDim, stream,
        sr_c.data_ptr(), si_c.data_ptr(), gr_c.data_ptr(), gi_c.data_ptr(),
        out_re.data_ptr(), out_im.data_ptr(),
        N, static_cast<int32_t>(target0), static_cast<int32_t>(target1), ctrl_mask);
    return {out_re, out_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("quantum_statevector_2q_gate", &quantum_statevector_2q_gate_op, "Multi-Control 2-Qubit Unitary Statevector Gate Ascend C");
}

EOF

cat <<'EOF' > /workspace/solution.py
import torch
import c2a_ext

def quantum_statevector_2q_gate(
    sv_re: torch.Tensor,
    sv_im: torch.Tensor,
    gate_re: torch.Tensor,
    gate_im: torch.Tensor,
    target0: int,
    target1: int,
    ctrl_mask: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.quantum_statevector_2q_gate(sv_re, sv_im, gate_re, gate_im, int(target0), int(target1), int(ctrl_mask))
EOF

cd /workspace
bash build.sh
