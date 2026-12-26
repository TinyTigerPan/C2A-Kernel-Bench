#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline for Kimi-K3 Superfused KDA Decode.
// Processes one (b, h) at a time with 16-row state chunks (no MTE2/V/MTE3 double-buffering),
// leaving clear optimization headroom (double-buffered 32-row chunks, WholeReduceSum batching).
constexpr int32_t DIM = 128;
constexpr int32_t CHUNK_V = 16;
constexpr float KDA_SCALE = 0.08838834764831845f;

class KimiK3KdaDecodeOracle {
public:
    __aicore__ inline KimiK3KdaDecodeOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR conv_state,
        GM_ADDR raw_g, GM_ADDR raw_beta, GM_ADDR a_log, GM_ADDR dt_bias,
        GM_ADDR state_indices, GM_ADDR state, GM_ADDR out,
        GM_ADDR output_gate, GM_ADDR norm_weight,
        int64_t B, int64_t H, int64_t slots,
        int32_t has_bias, int32_t has_lb, int32_t has_onorm,
        float lower_bound, float norm_eps) {
        this->B = B;
        this->H = H;
        this->Dtot = H * DIM;
        this->hasBias = has_bias;
        this->hasLb = has_lb;
        this->hasOnorm = has_onorm;
        this->lowerBound = lower_bound;
        this->normEps = norm_eps;

        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, B * 3 * Dtot);
        wGm.SetGlobalBuffer((__gm__ float*)weight, 3 * 4 * Dtot);
        biasGm.SetGlobalBuffer((__gm__ float*)bias, 3 * Dtot);
        csGm.SetGlobalBuffer((__gm__ bfloat16_t*)conv_state, slots * 3 * 3 * Dtot);
        rgGm.SetGlobalBuffer((__gm__ bfloat16_t*)raw_g, B * H * DIM);
        rbGm.SetGlobalBuffer((__gm__ bfloat16_t*)raw_beta, B * H);
        aLogGm.SetGlobalBuffer((__gm__ float*)a_log, H);
        dtBiasGm.SetGlobalBuffer((__gm__ float*)dt_bias, Dtot);
        idxGm.SetGlobalBuffer((__gm__ int32_t*)state_indices, B);
        stateGm.SetGlobalBuffer((__gm__ float*)state, slots * H * DIM * DIM);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, B * H * DIM);
        ogGm.SetGlobalBuffer((__gm__ bfloat16_t*)output_gate, B * H * DIM);
        nwGm.SetGlobalBuffer((__gm__ float*)norm_weight, DIM);

        pipe.InitBuffer(bf0Buf, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(bf1Buf, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(bf2Buf, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(bf3Buf, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(qBuf, DIM * sizeof(float));
        pipe.InitBuffer(kBuf, DIM * sizeof(float));
        pipe.InitBuffer(vBuf, DIM * sizeof(float));
        pipe.InitBuffer(decayBuf, DIM * sizeof(float));
        pipe.InitBuffer(oBuf, DIM * sizeof(float));
        pipe.InitBuffer(f0Buf, DIM * sizeof(float));
        pipe.InitBuffer(f1Buf, DIM * sizeof(float));
        pipe.InitBuffer(workBuf, DIM * sizeof(float));
        pipe.InitBuffer(redBuf, 16 * sizeof(float));
        pipe.InitBuffer(sChunkBuf, CHUNK_V * DIM * sizeof(float)); // 8 KB
        pipe.InitBuffer(i32Buf, 8 * sizeof(int32_t));
        pipe.InitBuffer(scBuf, 8 * sizeof(float));
    }

    __aicore__ inline void ComputeSilu(LocalTensor<float>& dst, LocalTensor<float>& src, LocalTensor<float>& tmp) {
        Muls(tmp, src, -1.0f, DIM);
        PipeBarrier<PIPE_V>();
        Mins(tmp, tmp, 80.0f, DIM);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, DIM);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, DIM);
        PipeBarrier<PIPE_V>();
        Div(dst, src, tmp, DIM);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeSigmoid(LocalTensor<float>& dst, LocalTensor<float>& src, LocalTensor<float>& tmp) {
        Muls(tmp, src, -1.0f, DIM);
        PipeBarrier<PIPE_V>();
        Mins(tmp, tmp, 80.0f, DIM);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, DIM);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, DIM);
        PipeBarrier<PIPE_V>();
        Duplicate(dst, 1.0f, DIM);
        PipeBarrier<PIPE_V>();
        Div(dst, dst, tmp, DIM);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RunConvSeg(
        int64_t b, int64_t slot, int64_t h, int32_t seg,
        LocalTensor<float>& outVec,
        LocalTensor<bfloat16_t>& bf0, LocalTensor<bfloat16_t>& bf1,
        LocalTensor<bfloat16_t>& bf2, LocalTensor<bfloat16_t>& bf3,
        LocalTensor<float>& f0, LocalTensor<float>& f1) {
        int64_t cOff = h * DIM;
        int64_t segOff = seg * Dtot + cOff;
        int64_t csSlotBase = slot * 3 * (3 * Dtot);
        int64_t csStrideTap = 3 * Dtot;
        int64_t wSegBase = seg * 4 * Dtot + cOff;

        // Load 3 conv_state taps and current x
        DataCopy(bf0, csGm[csSlotBase + 0 * csStrideTap + segOff], DIM);
        DataCopy(bf1, csGm[csSlotBase + 1 * csStrideTap + segOff], DIM);
        DataCopy(bf2, csGm[csSlotBase + 2 * csStrideTap + segOff], DIM);
        DataCopy(bf3, xGm[b * 3 * Dtot + segOff], DIM);
        PipeBarrier<PIPE_ALL>();

        // Update conv_state in-place: [0]<-bf1, [1]<-bf2, [2]<-bf3
        DataCopy(csGm[csSlotBase + 0 * csStrideTap + segOff], bf1, DIM);
        DataCopy(csGm[csSlotBase + 1 * csStrideTap + segOff], bf2, DIM);
        DataCopy(csGm[csSlotBase + 2 * csStrideTap + segOff], bf3, DIM);

        if (hasBias) {
            DataCopy(outVec, biasGm[segOff], DIM);
            PipeBarrier<PIPE_ALL>();
        } else {
            Duplicate(outVec, 0.0f, DIM);
            PipeBarrier<PIPE_V>();
        }

        // Tap 0
        DataCopy(f1, wGm[wSegBase + 0 * Dtot], DIM);
        Cast(f0, bf0, RoundMode::CAST_NONE, DIM);
        PipeBarrier<PIPE_ALL>();
        Mul(f0, f0, f1, DIM);
        PipeBarrier<PIPE_V>();
        Add(outVec, outVec, f0, DIM);
        PipeBarrier<PIPE_V>();

        // Tap 1
        DataCopy(f1, wGm[wSegBase + 1 * Dtot], DIM);
        Cast(f0, bf1, RoundMode::CAST_NONE, DIM);
        PipeBarrier<PIPE_ALL>();
        Mul(f0, f0, f1, DIM);
        PipeBarrier<PIPE_V>();
        Add(outVec, outVec, f0, DIM);
        PipeBarrier<PIPE_V>();

        // Tap 2
        DataCopy(f1, wGm[wSegBase + 2 * Dtot], DIM);
        Cast(f0, bf2, RoundMode::CAST_NONE, DIM);
        PipeBarrier<PIPE_ALL>();
        Mul(f0, f0, f1, DIM);
        PipeBarrier<PIPE_V>();
        Add(outVec, outVec, f0, DIM);
        PipeBarrier<PIPE_V>();

        // Tap 3 (current x)
        DataCopy(f1, wGm[wSegBase + 3 * Dtot], DIM);
        Cast(f0, bf3, RoundMode::CAST_NONE, DIM);
        PipeBarrier<PIPE_ALL>();
        Mul(f0, f0, f1, DIM);
        PipeBarrier<PIPE_V>();
        Add(outVec, outVec, f0, DIM);
        PipeBarrier<PIPE_V>();

        // SiLU
        ComputeSilu(outVec, outVec, f0);
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t total = B * H;

        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf2 = bf2Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf3 = bf3Buf.Get<bfloat16_t>();
        LocalTensor<float> qT = qBuf.Get<float>();
        LocalTensor<float> kT = kBuf.Get<float>();
        LocalTensor<float> vT = vBuf.Get<float>();
        LocalTensor<float> decayT = decayBuf.Get<float>();
        LocalTensor<float> oT = oBuf.Get<float>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> sChunk = sChunkBuf.Get<float>();
        LocalTensor<int32_t> i32T = i32Buf.Get<int32_t>();
        LocalTensor<float> scT = scBuf.Get<float>();

        DataCopyExtParams cp4{1, 4, 0, 0, 0};
        DataCopyExtParams cp2{1, 2, 0, 0, 0};
        DataCopyPadExtParams<int32_t> ppI32{false, 0, 0, 0};
        DataCopyPadExtParams<float> ppF32{false, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> ppBf{false, 0, 0, static_cast<bfloat16_t>(0)};

        for (int64_t gid = coreIdx; gid < total; gid += coreNum) {
            int64_t b = gid / H;
            int64_t h = gid % H;

            // Load slot = state_indices[b]
            DataCopyPad(i32T, idxGm[b], cp4, ppI32);
            PipeBarrier<PIPE_ALL>();
            int64_t slot = static_cast<int64_t>(i32T.GetValue(0));

            // 1. Conv1D + State Shift + SiLU for Q, K, V
            RunConvSeg(b, slot, h, 0, qT, bf0, bf1, bf2, bf3, f0, f1);
            RunConvSeg(b, slot, h, 1, kT, bf0, bf1, bf2, bf3, f0, f1);
            RunConvSeg(b, slot, h, 2, vT, bf0, bf1, bf2, bf3, f0, f1);

            // 2. L2 Norm on Q and K
            Mul(f0, qT, qT, DIM);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(red, f0, work, DIM);
            PipeBarrier<PIPE_ALL>();
            float qSq = red.GetValue(0) + 1.0e-6f;
            Duplicate(f0, qSq, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(red, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float qInv = red.GetValue(0);
            qInv = qInv * (1.5f - 0.5f * qSq * qInv * qInv);
            Muls(qT, qT, qInv * KDA_SCALE, DIM);
            PipeBarrier<PIPE_V>();

            Mul(f0, kT, kT, DIM);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(red, f0, work, DIM);
            PipeBarrier<PIPE_ALL>();
            float kSq = red.GetValue(0) + 1.0e-6f;
            Duplicate(f0, kSq, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(red, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float kInv = red.GetValue(0);
            kInv = kInv * (1.5f - 0.5f * kSq * kInv * kInv);
            Muls(kT, kT, kInv, DIM);
            PipeBarrier<PIPE_V>();

            // 3. Per-dim decay & beta
            DataCopyPad(scT, aLogGm[h], cp4, ppF32);
            PipeBarrier<PIPE_ALL>();
            float aLogVal = scT.GetValue(0);
            Duplicate(f0, aLogVal, 8);
            PipeBarrier<PIPE_V>();
            Exp(red, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float expA = red.GetValue(0);

            DataCopy(bf0, rgGm[(b * H + h) * DIM], DIM);
            DataCopy(f1, dtBiasGm[h * DIM], DIM);
            PipeBarrier<PIPE_ALL>();
            Cast(f0, bf0, RoundMode::CAST_NONE, DIM);
            PipeBarrier<PIPE_V>();
            Add(f0, f0, f1, DIM); // g_raw
            PipeBarrier<PIPE_V>();
            if (hasLb) {
                Muls(f0, f0, expA, DIM);
                PipeBarrier<PIPE_V>();
                ComputeSigmoid(f1, f0, decayT);
                Muls(f1, f1, lowerBound, DIM);
                PipeBarrier<PIPE_V>();
                Exp(decayT, f1, DIM);
                PipeBarrier<PIPE_V>();
            } else {
                // softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
                Abs(f1, f0, DIM);
                PipeBarrier<PIPE_V>();
                Muls(f1, f1, -1.0f, DIM);
                PipeBarrier<PIPE_V>();
                Exp(f1, f1, DIM);
                PipeBarrier<PIPE_V>();
                Adds(f1, f1, 1.0f, DIM);
                PipeBarrier<PIPE_V>();
                Ln(f1, f1, DIM);
                PipeBarrier<PIPE_V>();
                Maxs(f0, f0, 0.0f, DIM);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f1, DIM); // softplus(g_raw)
                PipeBarrier<PIPE_V>();
                Muls(f0, f0, -expA, DIM);
                PipeBarrier<PIPE_V>();
                Maxs(f0, f0, -80.0f, DIM);
                PipeBarrier<PIPE_V>();
                Exp(decayT, f0, DIM);
                PipeBarrier<PIPE_V>();
            }

            // beta = sigmoid(raw_beta[0, b, h])
            DataCopyPad(bf0, rbGm[b * H + h], cp2, ppBf);
            PipeBarrier<PIPE_ALL>();
            Cast(scT, bf0, RoundMode::CAST_NONE, 8);
            PipeBarrier<PIPE_ALL>();
            float betaRaw = scT.GetValue(0);
            float negBeta = -betaRaw;
            if (negBeta > 80.0f) negBeta = 80.0f;
            Duplicate(f0, negBeta, 8);
            PipeBarrier<PIPE_V>();
            Exp(red, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float beta = 1.0f / (1.0f + red.GetValue(0));
            PipeBarrier<PIPE_ALL>();

            // 4. 128x128 2D State Recurrence in CHUNK_V=16 row chunks
            int64_t stateBase = (slot * H + h) * DIM * DIM;
            for (int32_t v0 = 0; v0 < DIM; v0 += CHUNK_V) {
                DataCopy(sChunk, stateGm[stateBase + v0 * DIM], CHUNK_V * DIM);
                PipeBarrier<PIPE_ALL>();

                for (int32_t r = 0; r < CHUNK_V; ++r) {
                    int32_t rowOff = r * DIM;
                    // S[v, :] *= decay[:]
                    Mul(sChunk[rowOff], sChunk[rowOff], decayT, DIM);
                    PipeBarrier<PIPE_V>();
                    // pred_v = dot(S[v, :], k)
                    Mul(f0, sChunk[rowOff], kT, DIM);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(red, f0, work, DIM);
                    PipeBarrier<PIPE_ALL>();
                    float predV = red.GetValue(0);
                    float deltaV = (vT.GetValue(v0 + r) - predV) * beta;
                    PipeBarrier<PIPE_ALL>();
                    // S[v, :] += deltaV * k[:]
                    Axpy(sChunk[rowOff], kT, deltaV, DIM);
                    PipeBarrier<PIPE_V>();
                    // o[v] = dot(S[v, :], q)
                    Mul(f0, sChunk[rowOff], qT, DIM);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(red, f0, work, DIM);
                    PipeBarrier<PIPE_ALL>();
                    oT.SetValue(v0 + r, red.GetValue(0));
                    PipeBarrier<PIPE_ALL>();
                }

                DataCopy(stateGm[stateBase + v0 * DIM], sChunk, CHUNK_V * DIM);
                PipeBarrier<PIPE_ALL>();
            }

            // 5. Optional Gated Output RMSNorm + BF16 Store
            if (hasOnorm) {
                Mul(f0, oT, oT, DIM);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(red, f0, work, DIM);
                PipeBarrier<PIPE_ALL>();
                float meanSq = red.GetValue(0) / static_cast<float>(DIM) + normEps;
                Duplicate(f0, meanSq, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(red, f0, 8);
                PipeBarrier<PIPE_ALL>();
                float rstd = red.GetValue(0);
                rstd = rstd * (1.5f - 0.5f * meanSq * rstd * rstd);

                DataCopy(bf0, ogGm[(b * H + h) * DIM], DIM);
                DataCopy(f1, nwGm[0], DIM);
                PipeBarrier<PIPE_ALL>();
                Cast(f0, bf0, RoundMode::CAST_NONE, DIM);
                PipeBarrier<PIPE_V>();
                ComputeSigmoid(qT, f0, work); // qT = sigmoid(output_gate)
                Muls(oT, oT, rstd, DIM);
                PipeBarrier<PIPE_V>();
                Mul(oT, oT, f1, DIM);
                PipeBarrier<PIPE_V>();
                Mul(oT, oT, qT, DIM);
                PipeBarrier<PIPE_V>();
            }

            Cast(bf0, oT, RoundMode::CAST_RINT, DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[(b * H + h) * DIM], bf0, DIM);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, bf2Buf, bf3Buf;
    TBuf<TPosition::VECCALC> qBuf, kBuf, vBuf, decayBuf, oBuf, f0Buf, f1Buf, workBuf, redBuf, sChunkBuf, i32Buf, scBuf;
    GlobalTensor<bfloat16_t> xGm, csGm, rgGm, rbGm, outGm, ogGm;
    GlobalTensor<float> wGm, biasGm, aLogGm, dtBiasGm, stateGm, nwGm;
    GlobalTensor<int32_t> idxGm;
    int64_t B, H, Dtot;
    int32_t hasBias, hasLb, hasOnorm;
    float lowerBound, normEps;
};

extern "C" __global__ __aicore__ void kimi_k3_kda_decode_kernel(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR conv_state,
    GM_ADDR raw_g, GM_ADDR raw_beta, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR state_indices, GM_ADDR state, GM_ADDR out,
    GM_ADDR output_gate, GM_ADDR norm_weight,
    int64_t B, int64_t H, int64_t slots,
    int32_t has_bias, int32_t has_lb, int32_t has_onorm,
    float lower_bound, float norm_eps) {
    KimiK3KdaDecodeOracle op;
    op.Init(x, weight, bias, conv_state, raw_g, raw_beta, a_log, dt_bias,
            state_indices, state, out, output_gate, norm_weight,
            B, H, slots, has_bias, has_lb, has_onorm, lower_bound, norm_eps);
    op.Process();
}

void launch_kimi_k3_kda_decode(
    uint32_t blockDim, void* stream,
    void* x, void* weight, void* bias, void* conv_state,
    void* raw_g, void* raw_beta, void* a_log, void* dt_bias,
    void* state_indices, void* state, void* out,
    void* output_gate, void* norm_weight,
    int64_t B, int64_t H, int64_t slots,
    int32_t has_bias, int32_t has_lb, int32_t has_onorm,
    float lower_bound, float norm_eps) {
    kimi_k3_kda_decode_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(bias), reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<uint8_t*>(raw_g), reinterpret_cast<uint8_t*>(raw_beta),
        reinterpret_cast<uint8_t*>(a_log), reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(state_indices), reinterpret_cast<uint8_t*>(state),
        reinterpret_cast<uint8_t*>(out), reinterpret_cast<uint8_t*>(output_gate),
        reinterpret_cast<uint8_t*>(norm_weight),
        B, H, slots, has_bias, has_lb, has_onorm, lower_bound, norm_eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def kimi_k3_kda_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    lower_bound: float | None = None,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> None:
    if x.size(0) == 0:
        return
    c2a_ext.kimi_k3_kda_decode(
        x, weight, bias, conv_state, raw_g, raw_beta, a_log, dt_bias,
        state_indices, state, out, lower_bound, output_gate, norm_weight, float(norm_eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
