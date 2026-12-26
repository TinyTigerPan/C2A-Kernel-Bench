#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr int32_t NUM_EXPERTS = 256;
constexpr int32_t TOPK = 8;
constexpr int32_t BUFFER_NUM = 2;

template <typename IndexT>
class MuseSparkRoutingKernel {
public:
    __aicore__ inline MuseSparkRoutingKernel() {}

    __aicore__ inline void Init(
        GM_ADDR topk_w_gm, GM_ADDR topk_id_gm, GM_ADDR logits_gm, GM_ADDR bias_gm,
        GM_ADDR is_pad_gm, int32_t has_pad, int64_t pad_stride,
        int32_t num_tokens, int64_t stride_gm, int64_t stride_wm, int64_t stride_im,
        float multiplier, float route_scale, float division_eps, uint32_t block_num) {
        this->has_pad = has_pad;
        this->pad_stride = pad_stride;
        this->stride_gm = stride_gm;
        this->stride_wm = stride_wm;
        this->stride_im = stride_im;
        this->neg_multiplier = -multiplier;
        this->route_scale = route_scale;
        this->division_eps = division_eps;

        int32_t core_id = GetBlockIdx();
        int32_t base_per_core = num_tokens / static_cast<int32_t>(block_num);
        int32_t rem = num_tokens % static_cast<int32_t>(block_num);
        this->start_tok = core_id * base_per_core + (core_id < rem ? core_id : rem);
        this->core_toks = base_per_core + (core_id < rem ? 1 : 0);

        logitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_gm), static_cast<int64_t>(num_tokens) * stride_gm);
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_gm), NUM_EXPERTS);
        outWGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm), static_cast<int64_t>(num_tokens) * stride_wm);
        outIdGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(topk_id_gm), static_cast<int64_t>(num_tokens) * stride_im);
        if (has_pad) {
            padGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(is_pad_gm), static_cast<int64_t>(num_tokens) * pad_stride + 1);
        }

        pipe.InitBuffer(inQueue, BUFFER_NUM, NUM_EXPERTS * sizeof(float));
        pipe.InitBuffer(outWQueue, BUFFER_NUM, TOPK * sizeof(float));
        pipe.InitBuffer(outIdQueue, BUFFER_NUM, TOPK * sizeof(IndexT));
        pipe.InitBuffer(biasBuf, NUM_EXPERTS * sizeof(float));
        pipe.InitBuffer(onesBuf, NUM_EXPERTS * sizeof(float));
        pipe.InitBuffer(tmpBuf, NUM_EXPERTS * sizeof(float));
        pipe.InitBuffer(scoreBuf, NUM_EXPERTS * sizeof(float));
        pipe.InitBuffer(keyBuf, NUM_EXPERTS * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (core_toks <= 0) return;

        LocalTensor<float> biasLocal = biasBuf.Get<float>();
        LocalTensor<float> onesLocal = onesBuf.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
        LocalTensor<float> scoreLocal = scoreBuf.Get<float>();
        LocalTensor<float> keyLocal = keyBuf.Get<float>();

        DataCopy(biasLocal, biasGm, NUM_EXPERTS);
        Duplicate(onesLocal, 1.0f, NUM_EXPERTS);
        PipeBarrier<PIPE_ALL>();

        for (int32_t t = 0; t < core_toks; ++t) {
            int32_t tok = start_tok + t;
            bool is_padded = false;
            if (has_pad) {
                is_padded = (padGm.GetValue(static_cast<int64_t>(tok) * pad_stride) != 0);
            }

            if (is_padded) {
                LocalTensor<float> outWLocal = outWQueue.AllocTensor<float>();
                LocalTensor<IndexT> outIdLocal = outIdQueue.AllocTensor<IndexT>();
                for (int k = 0; k < TOPK; ++k) {
                    outWLocal.SetValue(k, 0.0f);
                    outIdLocal.SetValue(k, static_cast<IndexT>(-1));
                }
                outWQueue.EnQue(outWLocal);
                outIdQueue.EnQue(outIdLocal);
                CopyOut(tok);
                continue;
            }

            // CopyIn logits row
            LocalTensor<float> inLocal = inQueue.AllocTensor<float>();
            int64_t row_off = static_cast<int64_t>(tok) * stride_gm;
            if ((stride_gm & 7) == 0) {
                DataCopy(inLocal, logitsGm[row_off], NUM_EXPERTS);
            } else {
                DataCopyExtParams cp{1, static_cast<uint32_t>(NUM_EXPERTS * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
                DataCopyPad(inLocal, logitsGm[row_off], cp, pp);
            }
            inQueue.EnQue(inLocal);

            // Compute vectorized sigmoid + bias
            LocalTensor<float> xLocal = inQueue.DeQue<float>();
            Muls(tmpLocal, xLocal, neg_multiplier, NUM_EXPERTS);
            inQueue.FreeTensor(xLocal);
            Mins(tmpLocal, tmpLocal, 80.0f, NUM_EXPERTS);
            Maxs(tmpLocal, tmpLocal, -80.0f, NUM_EXPERTS);
            Exp(tmpLocal, tmpLocal, NUM_EXPERTS);
            Adds(tmpLocal, tmpLocal, 1.0f, NUM_EXPERTS);
            Div(scoreLocal, onesLocal, tmpLocal, NUM_EXPERTS);
            Add(keyLocal, scoreLocal, biasLocal, NUM_EXPERTS);
            PipeBarrier<PIPE_ALL>();

            // Stable lowest-index-wins Top-8 selection in UB
            float top_k[TOPK];
            float top_s[TOPK];
            int32_t top_i[TOPK];
            for (int k = 0; k < TOPK; ++k) {
                top_k[k] = -3.402823466e+38f;
                top_s[k] = 0.0f;
                top_i[k] = 0;
            }

            for (int32_t j = 0; j < NUM_EXPERTS; ++j) {
                float kv = keyLocal.GetValue(j);
                if (kv > top_k[TOPK - 1]) {
                    float sv = scoreLocal.GetValue(j);
                    int pos = TOPK - 1;
                    while (pos > 0 && kv > top_k[pos - 1]) {
                        top_k[pos] = top_k[pos - 1];
                        top_s[pos] = top_s[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_k[pos] = kv;
                    top_s[pos] = sv;
                    top_i[pos] = j;
                }
            }

            float sum_s = 0.0f;
            for (int k = 0; k < TOPK; ++k) sum_s += top_s[k];
            float inv = route_scale / (sum_s + division_eps);

            LocalTensor<float> outWLocal = outWQueue.AllocTensor<float>();
            LocalTensor<IndexT> outIdLocal = outIdQueue.AllocTensor<IndexT>();
            for (int k = 0; k < TOPK; ++k) {
                outWLocal.SetValue(k, top_s[k] * inv);
                outIdLocal.SetValue(k, static_cast<IndexT>(top_i[k]));
            }
            outWQueue.EnQue(outWLocal);
            outIdQueue.EnQue(outIdLocal);
            CopyOut(tok);
        }
    }

private:
    __aicore__ inline void CopyOut(int32_t tok) {
        LocalTensor<float> outWLocal = outWQueue.DeQue<float>();
        LocalTensor<IndexT> outIdLocal = outIdQueue.DeQue<IndexT>();
        int64_t w_off = static_cast<int64_t>(tok) * stride_wm;
        int64_t i_off = static_cast<int64_t>(tok) * stride_im;
        if ((stride_wm & 7) == 0) {
            DataCopy(outWGm[w_off], outWLocal, TOPK);
        } else {
            DataCopyExtParams cpw{1, static_cast<uint32_t>(TOPK * sizeof(float)), 0, 0, 0};
            DataCopyPad(outWGm[w_off], outWLocal, cpw);
        }
        if (((stride_im * sizeof(IndexT)) & 31) == 0) {
            DataCopy(outIdGm[i_off], outIdLocal, TOPK);
        } else {
            DataCopyExtParams cpi{1, static_cast<uint32_t>(TOPK * sizeof(IndexT)), 0, 0, 0};
            DataCopyPad(outIdGm[i_off], outIdLocal, cpi);
        }
        outWQueue.FreeTensor(outWLocal);
        outIdQueue.FreeTensor(outIdLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outWQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outIdQueue;
    TBuf<TPosition::VECCALC> biasBuf, onesBuf, tmpBuf, scoreBuf, keyBuf;
    GlobalTensor<float> logitsGm, biasGm, outWGm;
    GlobalTensor<IndexT> outIdGm;
    GlobalTensor<uint8_t> padGm;
    int32_t has_pad = 0, start_tok = 0, core_toks = 0;
    int64_t pad_stride = 0, stride_gm = 256, stride_wm = 8, stride_im = 8;
    float neg_multiplier = -1.0f, route_scale = 1.0f, division_eps = 1e-6f;
};
} // namespace

extern "C" __global__ __aicore__ void routing_int32_kernel(
    GM_ADDR topk_w_gm, GM_ADDR topk_id_gm, GM_ADDR logits_gm, GM_ADDR bias_gm,
    GM_ADDR is_pad_gm, int32_t has_pad, int64_t pad_stride,
    int32_t num_tokens, int64_t stride_gm, int64_t stride_wm, int64_t stride_im,
    float multiplier, float route_scale, float division_eps, uint32_t block_num) {
    MuseSparkRoutingKernel<int32_t> op;
    op.Init(topk_w_gm, topk_id_gm, logits_gm, bias_gm, is_pad_gm, has_pad, pad_stride,
            num_tokens, stride_gm, stride_wm, stride_im, multiplier, route_scale, division_eps, block_num);
    op.Process();
}

extern "C" __global__ __aicore__ void routing_int64_kernel(
    GM_ADDR topk_w_gm, GM_ADDR topk_id_gm, GM_ADDR logits_gm, GM_ADDR bias_gm,
    GM_ADDR is_pad_gm, int32_t has_pad, int64_t pad_stride,
    int32_t num_tokens, int64_t stride_gm, int64_t stride_wm, int64_t stride_im,
    float multiplier, float route_scale, float division_eps, uint32_t block_num) {
    MuseSparkRoutingKernel<int64_t> op;
    op.Init(topk_w_gm, topk_id_gm, logits_gm, bias_gm, is_pad_gm, has_pad, pad_stride,
            num_tokens, stride_gm, stride_wm, stride_im, multiplier, route_scale, division_eps, block_num);
    op.Process();
}

void launch_muse_spark_routing(
    void* stream, void* topk_w, void* topk_id, void* logits, void* bias,
    void* is_pad, int32_t has_pad, int64_t pad_stride,
    int32_t num_tokens, int64_t stride_gm, int64_t stride_wm, int64_t stride_im,
    float multiplier, float route_scale, float division_eps, int is_int64, uint32_t block_num) {
    if (is_int64) {
        routing_int64_kernel<<<block_num, nullptr, stream>>>(
            topk_w, topk_id, logits, bias, is_pad, has_pad, pad_stride,
            num_tokens, stride_gm, stride_wm, stride_im, multiplier, route_scale, division_eps, block_num);
    } else {
        routing_int32_kernel<<<block_num, nullptr, stream>>>(
            topk_w, topk_id, logits, bias, is_pad, has_pad, pad_stride,
            num_tokens, stride_gm, stride_wm, stride_im, multiplier, route_scale, division_eps, block_num);
    }
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>

void launch_muse_spark_routing(
    void* stream, void* topk_w, void* topk_id, void* logits, void* bias,
    void* is_pad, int32_t has_pad, int64_t pad_stride,
    int32_t num_tokens, int64_t stride_gm, int64_t stride_wm, int64_t stride_im,
    float multiplier, float route_scale, float division_eps, int is_int64, uint32_t block_num);

void muse_spark_routing(at::Tensor topk_weights, at::Tensor topk_ids,
                        at::Tensor logits, at::Tensor bias,
                        double multiplier, double route_scale, double division_eps,
                        c10::optional<at::Tensor> is_padding) {
    TORCH_CHECK(logits.dim() == 2 && logits.size(1) == 256 && logits.scalar_type() == at::ScalarType::Float,
                "logits must be [tokens, 256] float32");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == 256 && bias.scalar_type() == at::ScalarType::Float,
                "bias must be [256] float32");
    int32_t tokens = static_cast<int32_t>(logits.size(0));
    if (tokens == 0) return;
    int is_int64 = (topk_ids.scalar_type() == at::ScalarType::Long) ? 1 : 0;
    TORCH_CHECK(is_int64 || topk_ids.scalar_type() == at::ScalarType::Int, "topk_ids must be int32 or int64");

    void* tw = topk_weights.data_ptr();
    void* ti = topk_ids.data_ptr();
    void* lg = logits.data_ptr();
    void* bs = bias.data_ptr();
    int32_t has_pad = is_padding.has_value() ? 1 : 0;
    void* pd = has_pad ? is_padding->data_ptr() : nullptr;
    int64_t p_stride = has_pad ? is_padding->stride(0) : 0;
    int64_t s_gm = logits.stride(0);
    int64_t s_wm = topk_weights.stride(0);
    int64_t s_im = topk_ids.stride(0);
    float mul_f = static_cast<float>(multiplier);
    float rs_f = static_cast<float>(route_scale);
    float eps_f = static_cast<float>(division_eps);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_muse_spark_routing");
    cmd.SetCustomHandler([stream, tw, ti, lg, bs, pd, has_pad, p_stride, tokens, s_gm, s_wm, s_im, mul_f, rs_f, eps_f, is_int64]() -> int {
        int64_t aiv_num = 40;
        aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
        uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
        if (static_cast<uint32_t>(tokens) < block_num) block_num = static_cast<uint32_t>(tokens);
        launch_muse_spark_routing(stream, tw, ti, lg, bs, pd, has_pad, p_stride,
                                  tokens, s_gm, s_wm, s_im, mul_f, rs_f, eps_f, is_int64, block_num);
        return 0;
    });
    cmd.Run();
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("muse_spark_routing", &muse_spark_routing, "Ascend C Muse Spark MoE Routing");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
from typing import Optional
import torch
import torch_npu  # noqa: F401
import c2a_ext


def muse_spark_routing(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    multiplier: float,
    route_scale: float,
    division_eps: float,
    is_padding: Optional[torch.Tensor] = None,
) -> None:
    c2a_ext.muse_spark_routing(
        topk_weights, topk_ids, logits, bias,
        float(multiplier), float(route_scale), float(division_eps), is_padding,
    )
SOL_EOF

bash /workspace/build.sh
python3 /workspace/dev_bench.py
