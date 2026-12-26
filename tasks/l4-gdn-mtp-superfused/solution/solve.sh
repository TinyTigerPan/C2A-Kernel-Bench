#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr int32_t D = 128;
constexpr int32_t S_ELEMS = D * D;

template <typename StateT>
class GdnMtpKernel {
public:
    __aicore__ inline GdnMtpKernel() {}

    __aicore__ inline void Init(
        GM_ADDR mixed_qkv, GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR a_log_gm, GM_ADDR dt_bias_gm,
        GM_ADDR state_idx_gm, GM_ADDR cu_seq_gm, GM_ADDR num_acc_gm, GM_ADDR state_gm,
        GM_ADDR gate_gm, GM_ADDR norm_w_gm, GM_ADDR out_gm,
        int32_t num_req, int32_t H, int32_t HV, int32_t width,
        int32_t dt_bias_type, int32_t norm_w_is_bf16, int32_t use_sigmoid_gate,
        float scale, float norm_eps,
        int64_t s_mixed, int64_t s_a, int64_t s_b, int64_t s_gate, int64_t s_state_slot,
        uint32_t block_num) {
        this->num_req = num_req;
        this->H = H;
        this->HV = HV;
        this->ratio = HV / H;
        this->width = width;
        this->dt_bias_type = dt_bias_type;
        this->norm_w_is_bf16 = norm_w_is_bf16;
        this->use_sigmoid_gate = use_sigmoid_gate;
        this->scale = scale;
        this->norm_eps = norm_eps;
        this->s_mixed = s_mixed;
        this->s_a = s_a;
        this->s_b = s_b;
        this->s_gate = s_gate;
        this->s_state_slot = s_state_slot;

        int32_t total_tasks = num_req * HV;
        int32_t core_id = GetBlockIdx();
        int32_t base = total_tasks / static_cast<int32_t>(block_num);
        int32_t rem = total_tasks % static_cast<int32_t>(block_num);
        this->start_task = core_id * base + (core_id < rem ? core_id : rem);
        this->core_tasks = base + (core_id < rem ? 1 : 0);

        mixedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_qkv), 1LL << 38);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm), 1LL << 34);
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm), 1LL << 34);
        aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm), HV);
        dtBiasF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm), HV);
        dtBiasBf16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dt_bias_gm), HV);
        dtBiasFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dt_bias_gm), HV);
        stateIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_idx_gm), static_cast<int64_t>(num_req) * width);
        cuSeqGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cu_seq_gm), num_req + 1);
        numAccGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_acc_gm), num_req);
        stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ StateT*>(state_gm), 1LL << 38);
        gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_gm), 1LL << 38);
        normWF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_gm), D);
        normWBf16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm), D);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm), 1LL << 38);

        pipe.InitBuffer(stInQ, 1, S_ELEMS * sizeof(StateT));
        pipe.InitBuffer(stOutQ, 1, S_ELEMS * sizeof(StateT));
        pipe.InitBuffer(vecInQ, 1, D * sizeof(bfloat16_t));
        pipe.InitBuffer(outQ, 1, D * sizeof(bfloat16_t));
        pipe.InitBuffer(nwInQ, 1, D * sizeof(float));

        pipe.InitBuffer(stateBuf, S_ELEMS * sizeof(float));
        pipe.InitBuffer(qBuf, D * sizeof(float));
        pipe.InitBuffer(kBuf, D * sizeof(float));
        pipe.InitBuffer(vBuf, D * sizeof(float));
        pipe.InitBuffer(oBuf, D * sizeof(float));
        pipe.InitBuffer(gBuf, D * sizeof(float));
        pipe.InitBuffer(nwBuf, D * sizeof(float));
        pipe.InitBuffer(tmpBuf, D * sizeof(float));
        pipe.InitBuffer(onesBuf, D * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (core_tasks <= 0) return;

        LocalTensor<float> S = stateBuf.Get<float>();
        LocalTensor<float> qL = qBuf.Get<float>();
        LocalTensor<float> kL = kBuf.Get<float>();
        LocalTensor<float> vL = vBuf.Get<float>();
        LocalTensor<float> oL = oBuf.Get<float>();
        LocalTensor<float> gL = gBuf.Get<float>();
        LocalTensor<float> nwL = nwBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> ones = onesBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        Duplicate(ones, 1.0f, D);

        if (norm_w_is_bf16) {
            LocalTensor<bfloat16_t> nwIn = vecInQ.AllocTensor<bfloat16_t>();
            DataCopy(nwIn, normWBf16Gm, D);
            vecInQ.EnQue(nwIn);
            nwIn = vecInQ.DeQue<bfloat16_t>();
            Cast(nwL, nwIn, RoundMode::CAST_NONE, D);
            vecInQ.FreeTensor(nwIn);
        } else {
            LocalTensor<float> nwIn = nwInQ.AllocTensor<float>();
            DataCopy(nwIn, normWF32Gm, D);
            nwInQ.EnQue(nwIn);
            nwIn = nwInQ.DeQue<float>();
            Adds(nwL, nwIn, 0.0f, D);
            nwInQ.FreeTensor(nwIn);
        }

        for (int32_t idx = 0; idx < core_tasks; ++idx) {
            int32_t task = start_task + idx;
            int32_t req = task / HV;
            int32_t vh = task % HV;
            int32_t kh = vh / ratio;

            int32_t bos = cuSeqGm.GetValue(req);
            int32_t eos = cuSeqGm.GetValue(req + 1);
            int32_t ntok = eos - bos;
            if (ntok <= 0) continue;

            int32_t acc = numAccGm.GetValue(req);
            int32_t src_slot = (acc > 0 && acc <= width) ? stateIdxGm.GetValue(req * width + acc - 1) : 0;

            if (src_slot <= 0 || ntok > width) {
                LocalTensor<bfloat16_t> zOut = outQ.AllocTensor<bfloat16_t>();
                Duplicate(tmp, 0.0f, D);
                Cast(zOut, tmp, RoundMode::CAST_RINT, D);
                outQ.EnQue(zOut);
                zOut = outQ.DeQue<bfloat16_t>();
                for (int32_t t = 0; t < ntok; ++t) {
                    int64_t o_off = (static_cast<int64_t>(bos + t) * HV + vh) * D;
                    DataCopy(outGm[o_off], zOut, D);
                }
                outQ.FreeTensor(zOut);
                continue;
            }

            int64_t head_off = static_cast<int64_t>(vh) * S_ELEMS;
            {
                LocalTensor<StateT> stIn = stInQ.AllocTensor<StateT>();
                DataCopy(stIn, stateGm[static_cast<int64_t>(src_slot) * s_state_slot + head_off], S_ELEMS);
                stInQ.EnQue(stIn);
                stIn = stInQ.DeQue<StateT>();
                Cast(S, stIn, RoundMode::CAST_NONE, S_ELEMS);
                stInQ.FreeTensor(stIn);
            }

            float a_log_v = aLogGm.GetValue(vh);
            float dt_b = 0.0f;
            if (dt_bias_type == 0) {
                dt_b = dtBiasF32Gm.GetValue(vh);
            } else if (dt_bias_type == 1) {
                LocalTensor<bfloat16_t> b1 = vecInQ.AllocTensor<bfloat16_t>();
                b1.SetValue(0, dtBiasBf16Gm.GetValue(vh));
                PipeBarrier<PIPE_ALL>();
                Cast(tmp, b1, RoundMode::CAST_NONE, 16);
                PipeBarrier<PIPE_ALL>();
                dt_b = tmp.GetValue(0);
                vecInQ.FreeTensor(b1);
            } else {
                LocalTensor<half> h1 = vecInQ.AllocTensor<half>();
                h1.SetValue(0, dtBiasFp16Gm.GetValue(vh));
                PipeBarrier<PIPE_ALL>();
                Cast(tmp, h1, RoundMode::CAST_NONE, 16);
                PipeBarrier<PIPE_ALL>();
                dt_b = tmp.GetValue(0);
                vecInQ.FreeTensor(h1);
            }

            Duplicate(tmp, a_log_v, 16);
            Exp(tmp, tmp, 16);
            PipeBarrier<PIPE_ALL>();
            float exp_alog = tmp.GetValue(0);

            for (int32_t t = 0; t < ntok; ++t) {
                int32_t tok = bos + t;
                int64_t m_base = static_cast<int64_t>(tok) * s_mixed;

                LoadBf16Vec128(qL, mixedGm, m_base + static_cast<int64_t>(kh) * D);
                LoadBf16Vec128(kL, mixedGm, m_base + static_cast<int64_t>(H + kh) * D);
                LoadBf16Vec128(vL, mixedGm, m_base + static_cast<int64_t>(2 * H + vh) * D);

                Mul(tmp, qL, qL, D);
                ReduceSum(red, tmp, tmp, D);
                Adds(red, red, 1.0e-6f, 8);
                Sqrt(red, red, 8);
                PipeBarrier<PIPE_ALL>();
                float q_sc = scale / red.GetValue(0);
                Muls(qL, qL, q_sc, D);

                Mul(tmp, kL, kL, D);
                ReduceSum(red, tmp, tmp, D);
                Adds(red, red, 1.0e-6f, 8);
                Sqrt(red, red, 8);
                PipeBarrier<PIPE_ALL>();
                float k_sc = 1.0f / red.GetValue(0);
                Muls(kL, kL, k_sc, D);

                float a_val = LoadSingleBf16(aGm, static_cast<int64_t>(tok) * s_a + vh, tmp);
                float b_val = LoadSingleBf16(bGm, static_cast<int64_t>(tok) * s_b + vh, tmp);
                float x_sp = a_val + dt_b;
                float sp = x_sp;
                if (x_sp <= 20.0f) {
                    Duplicate(tmp, x_sp, 16);
                    Exp(tmp, tmp, 16);
                    Adds(tmp, tmp, 1.0f, 16);
                    Ln(tmp, tmp, 16);
                    PipeBarrier<PIPE_ALL>();
                    sp = tmp.GetValue(0);
                }
                float g_val = -exp_alog * sp;
                Duplicate(tmp, g_val, 16);
                Exp(tmp, tmp, 16);
                PipeBarrier<PIPE_ALL>();
                float decay = tmp.GetValue(0);

                Duplicate(tmp, -b_val, 16);
                Mins(tmp, tmp, 80.0f, 16);
                Maxs(tmp, tmp, -80.0f, 16);
                Exp(tmp, tmp, 16);
                Adds(tmp, tmp, 1.0f, 16);
                PipeBarrier<PIPE_ALL>();
                float beta = 1.0f / tmp.GetValue(0);

                Muls(S, S, decay, S_ELEMS);
                PipeBarrier<PIPE_ALL>();
                for (int32_t r = 0; r < D; ++r) {
                    LocalTensor<float> row = S[r * D];
                    Mul(tmp, row, kL, D);
                    ReduceSum(red, tmp, tmp, D);
                    PipeBarrier<PIPE_ALL>();
                    float v_pred = red.GetValue(0);
                    float d_val = (vL.GetValue(r) - v_pred) * beta;
                    Axpy(row, kL, d_val, D);
                    Mul(tmp, row, qL, D);
                    ReduceSum(red, tmp, tmp, D);
                    PipeBarrier<PIPE_ALL>();
                    oL.SetValue(r, red.GetValue(0));
                }
                PipeBarrier<PIPE_ALL>();

                LocalTensor<bfloat16_t> oBf = vecInQ.AllocTensor<bfloat16_t>();
                Cast(oBf, oL, RoundMode::CAST_RINT, D);
                Cast(oL, oBf, RoundMode::CAST_NONE, D);
                vecInQ.FreeTensor(oBf);

                int32_t dst_slot = stateIdxGm.GetValue(req * width + t);
                if (dst_slot > 0) {
                    LocalTensor<StateT> stOut = stOutQ.AllocTensor<StateT>();
                    Cast(stOut, S, RoundMode::CAST_RINT, S_ELEMS);
                    stOutQ.EnQue(stOut);
                    stOut = stOutQ.DeQue<StateT>();
                    DataCopy(stateGm[static_cast<int64_t>(dst_slot) * s_state_slot + head_off], stOut, S_ELEMS);
                    stOutQ.FreeTensor(stOut);
                }

                Mul(tmp, oL, oL, D);
                ReduceSum(red, tmp, tmp, D);
                Muls(red, red, 1.0f / static_cast<float>(D), 8);
                Adds(red, red, norm_eps, 8);
                Sqrt(red, red, 8);
                PipeBarrier<PIPE_ALL>();
                float rstd = 1.0f / red.GetValue(0);

                LoadBf16Vec128(gL, gateGm, static_cast<int64_t>(tok) * s_gate + static_cast<int64_t>(vh) * D);
                Muls(tmp, gL, -1.0f, D);
                Mins(tmp, tmp, 80.0f, D);
                Maxs(tmp, tmp, -80.0f, D);
                Exp(tmp, tmp, D);
                Adds(tmp, tmp, 1.0f, D);
                Div(tmp, ones, tmp, D);
                if (!use_sigmoid_gate) {
                    Mul(tmp, gL, tmp, D);
                }
                Muls(oL, oL, rstd, D);
                Mul(oL, oL, nwL, D);
                Mul(oL, oL, tmp, D);

                LocalTensor<bfloat16_t> outL = outQ.AllocTensor<bfloat16_t>();
                Cast(outL, oL, RoundMode::CAST_RINT, D);
                outQ.EnQue(outL);
                outL = outQ.DeQue<bfloat16_t>();
                int64_t o_off = (static_cast<int64_t>(tok) * HV + vh) * D;
                DataCopy(outGm[o_off], outL, D);
                outQ.FreeTensor(outL);
            }
        }
    }

private:
    __aicore__ inline void LoadBf16Vec128(LocalTensor<float>& dst, GlobalTensor<bfloat16_t>& gm, int64_t off) {
        LocalTensor<bfloat16_t> inL = vecInQ.AllocTensor<bfloat16_t>();
        if ((off & 15) == 0) {
            DataCopy(inL, gm[off], D);
        } else {
            DataCopyExtParams cp{1, static_cast<uint32_t>(D * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pp{false, 0, 0, static_cast<bfloat16_t>(0)};
            DataCopyPad(inL, gm[off], cp, pp);
        }
        vecInQ.EnQue(inL);
        inL = vecInQ.DeQue<bfloat16_t>();
        Cast(dst, inL, RoundMode::CAST_NONE, D);
        vecInQ.FreeTensor(inL);
    }

    __aicore__ inline float LoadSingleBf16(GlobalTensor<bfloat16_t>& gm, int64_t off, LocalTensor<float>& tmp) {
        LocalTensor<bfloat16_t> inL = vecInQ.AllocTensor<bfloat16_t>();
        inL.SetValue(0, gm.GetValue(off));
        PipeBarrier<PIPE_ALL>();
        Cast(tmp, inL, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_ALL>();
        float val = tmp.GetValue(0);
        vecInQ.FreeTensor(inL);
        return val;
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> stInQ, vecInQ, nwInQ;
    TQue<QuePosition::VECOUT, 1> stOutQ, outQ;
    TBuf<TPosition::VECCALC> stateBuf, qBuf, kBuf, vBuf, oBuf, gBuf, nwBuf, tmpBuf, onesBuf, redBuf;
    GlobalTensor<bfloat16_t> mixedGm, aGm, bGm, dtBiasBf16Gm, gateGm, normWBf16Gm, outGm;
    GlobalTensor<half> dtBiasFp16Gm;
    GlobalTensor<float> aLogGm, dtBiasF32Gm, normWF32Gm;
    GlobalTensor<int32_t> stateIdxGm, cuSeqGm, numAccGm;
    GlobalTensor<StateT> stateGm;
    int32_t num_req = 0, H = 0, HV = 0, ratio = 1, width = 1;
    int32_t dt_bias_type = 0, norm_w_is_bf16 = 0, use_sigmoid_gate = 0;
    int32_t start_task = 0, core_tasks = 0;
    float scale = 1.0f, norm_eps = 1e-6f;
    int64_t s_mixed = 0, s_a = 0, s_b = 0, s_gate = 0, s_state_slot = 0;
};
} // namespace

extern "C" __global__ __aicore__ void gdn_mtp_bf16_kernel(
    GM_ADDR mixed_qkv, GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR a_log_gm, GM_ADDR dt_bias_gm,
    GM_ADDR state_idx_gm, GM_ADDR cu_seq_gm, GM_ADDR num_acc_gm, GM_ADDR state_gm,
    GM_ADDR gate_gm, GM_ADDR norm_w_gm, GM_ADDR out_gm,
    int32_t num_req, int32_t H, int32_t HV, int32_t width,
    int32_t dt_bias_type, int32_t norm_w_is_bf16, int32_t use_sigmoid_gate,
    float scale, float norm_eps,
    int64_t s_mixed, int64_t s_a, int64_t s_b, int64_t s_gate, int64_t s_state_slot,
    uint32_t block_num) {
    GdnMtpKernel<bfloat16_t> op;
    op.Init(mixed_qkv, a_gm, b_gm, a_log_gm, dt_bias_gm, state_idx_gm, cu_seq_gm, num_acc_gm, state_gm,
            gate_gm, norm_w_gm, out_gm, num_req, H, HV, width, dt_bias_type, norm_w_is_bf16, use_sigmoid_gate,
            scale, norm_eps, s_mixed, s_a, s_b, s_gate, s_state_slot, block_num);
    op.Process();
}

extern "C" __global__ __aicore__ void gdn_mtp_fp16_kernel(
    GM_ADDR mixed_qkv, GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR a_log_gm, GM_ADDR dt_bias_gm,
    GM_ADDR state_idx_gm, GM_ADDR cu_seq_gm, GM_ADDR num_acc_gm, GM_ADDR state_gm,
    GM_ADDR gate_gm, GM_ADDR norm_w_gm, GM_ADDR out_gm,
    int32_t num_req, int32_t H, int32_t HV, int32_t width,
    int32_t dt_bias_type, int32_t norm_w_is_bf16, int32_t use_sigmoid_gate,
    float scale, float norm_eps,
    int64_t s_mixed, int64_t s_a, int64_t s_b, int64_t s_gate, int64_t s_state_slot,
    uint32_t block_num) {
    GdnMtpKernel<half> op;
    op.Init(mixed_qkv, a_gm, b_gm, a_log_gm, dt_bias_gm, state_idx_gm, cu_seq_gm, num_acc_gm, state_gm,
            gate_gm, norm_w_gm, out_gm, num_req, H, HV, width, dt_bias_type, norm_w_is_bf16, use_sigmoid_gate,
            scale, norm_eps, s_mixed, s_a, s_b, s_gate, s_state_slot, block_num);
    op.Process();
}

void launch_gdn_mtp(
    void* stream, void* mixed_qkv, void* a_gm, void* b_gm, void* a_log_gm, void* dt_bias_gm,
    void* state_idx_gm, void* cu_seq_gm, void* num_acc_gm, void* state_gm,
    void* gate_gm, void* norm_w_gm, void* out_gm,
    int32_t num_req, int32_t H, int32_t HV, int32_t width,
    int32_t dt_bias_type, int32_t norm_w_is_bf16, int32_t use_sigmoid_gate, int32_t state_is_fp16,
    float scale, float norm_eps,
    int64_t s_mixed, int64_t s_a, int64_t s_b, int64_t s_gate, int64_t s_state_slot,
    uint32_t block_num) {
    if (state_is_fp16) {
        gdn_mtp_fp16_kernel<<<block_num, nullptr, stream>>>(
            mixed_qkv, a_gm, b_gm, a_log_gm, dt_bias_gm, state_idx_gm, cu_seq_gm, num_acc_gm, state_gm,
            gate_gm, norm_w_gm, out_gm, num_req, H, HV, width, dt_bias_type, norm_w_is_bf16, use_sigmoid_gate,
            scale, norm_eps, s_mixed, s_a, s_b, s_gate, s_state_slot, block_num);
    } else {
        gdn_mtp_bf16_kernel<<<block_num, nullptr, stream>>>(
            mixed_qkv, a_gm, b_gm, a_log_gm, dt_bias_gm, state_idx_gm, cu_seq_gm, num_acc_gm, state_gm,
            gate_gm, norm_w_gm, out_gm, num_req, H, HV, width, dt_bias_type, norm_w_is_bf16, use_sigmoid_gate,
            scale, norm_eps, s_mixed, s_a, s_b, s_gate, s_state_slot, block_num);
    }
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>

void launch_gdn_mtp(
    void* stream, void* mixed_qkv, void* a_gm, void* b_gm, void* a_log_gm, void* dt_bias_gm,
    void* state_idx_gm, void* cu_seq_gm, void* num_acc_gm, void* state_gm,
    void* gate_gm, void* norm_w_gm, void* out_gm,
    int32_t num_req, int32_t H, int32_t HV, int32_t width,
    int32_t dt_bias_type, int32_t norm_w_is_bf16, int32_t use_sigmoid_gate, int32_t state_is_fp16,
    float scale, float norm_eps,
    int64_t s_mixed, int64_t s_a, int64_t s_b, int64_t s_gate, int64_t s_state_slot,
    uint32_t block_num);

void gdn_decode_16bit(
    at::Tensor mixed_qkv, at::Tensor a, at::Tensor b,
    at::Tensor a_log, at::Tensor dt_bias,
    at::Tensor state_indices, at::Tensor cu_seqlens,
    at::Tensor num_accepted_tokens, at::Tensor state,
    at::Tensor output_gate, at::Tensor norm_weight, at::Tensor out,
    int64_t H, int64_t HV, double scale, double norm_eps, bool use_sigmoid_gate) {
    int32_t num_req = static_cast<int32_t>(state_indices.size(0));
    int32_t width = static_cast<int32_t>(state_indices.size(1));
    if (num_req == 0) return;

    int32_t dt_bias_type = (dt_bias.scalar_type() == at::ScalarType::Float) ? 0 :
                           (dt_bias.scalar_type() == at::ScalarType::BFloat16 ? 1 : 2);
    int32_t norm_w_is_bf16 = (norm_weight.scalar_type() == at::ScalarType::BFloat16) ? 1 : 0;
    int32_t state_is_fp16 = (state.scalar_type() == at::ScalarType::Half) ? 1 : 0;
    int32_t sig_flag = use_sigmoid_gate ? 1 : 0;

    void* p_mqkv = mixed_qkv.data_ptr();
    void* p_a = a.data_ptr();
    void* p_b = b.data_ptr();
    void* p_alog = a_log.data_ptr();
    void* p_dtb = dt_bias.data_ptr();
    void* p_sidx = state_indices.data_ptr();
    void* p_cu = cu_seqlens.data_ptr();
    void* p_acc = num_accepted_tokens.data_ptr();
    void* p_st = state.data_ptr();
    void* p_gate = output_gate.data_ptr();
    void* p_nw = norm_weight.data_ptr();
    void* p_out = out.data_ptr();

    int64_t s_mixed = mixed_qkv.stride(0);
    int64_t s_a = a.stride(0);
    int64_t s_b = b.stride(0);
    int64_t s_gate = output_gate.stride(0);
    int64_t s_state_slot = state.stride(0);
    int32_t H32 = static_cast<int32_t>(H);
    int32_t HV32 = static_cast<int32_t>(HV);
    float sc_f = static_cast<float>(scale);
    float eps_f = static_cast<float>(norm_eps);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_gdn_mtp_decode");
    cmd.SetCustomHandler([=]() -> int {
        int64_t aiv_num = 40;
        aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
        uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
        uint32_t total_tasks = static_cast<uint32_t>(num_req * HV32);
        if (total_tasks < block_num) block_num = total_tasks;
        launch_gdn_mtp(stream, p_mqkv, p_a, p_b, p_alog, p_dtb, p_sidx, p_cu, p_acc, p_st,
                       p_gate, p_nw, p_out, num_req, H32, HV32, width, dt_bias_type, norm_w_is_bf16,
                       sig_flag, state_is_fp16, sc_f, eps_f, s_mixed, s_a, s_b, s_gate, s_state_slot, block_num);
        return 0;
    });
    cmd.Run();
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gdn_decode_16bit", &gdn_decode_16bit, "Ascend C GDN MTP 16-bit Decode");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def gdn_decode_16bit(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    H: int,
    HV: int,
    scale: float,
    norm_eps: float,
    use_sigmoid_gate: bool,
) -> None:
    c2a_ext.gdn_decode_16bit(
        mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
        num_accepted_tokens, state, output_gate, norm_weight, out,
        int(H), int(HV), float(scale), float(norm_eps), bool(use_sigmoid_gate),
    )
SOL_EOF

bash /workspace/build.sh
