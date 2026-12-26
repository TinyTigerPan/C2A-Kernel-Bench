#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr int32_t kTileV = 4096;
constexpr int32_t kMaxK = 64;
constexpr float kNegInf = -__builtin_huge_valf();

class TopkNucleusSamplingKernel {
public:
    __aicore__ inline TopkNucleusSamplingKernel() {}

    __aicore__ inline void Init(
        GM_ADDR logits_gm, GM_ADDR out_idx_gm, GM_ADDR out_prob_gm,
        int32_t B_, int32_t V_, int32_t K_, float top_p_, float inv_temp_) {
        B = B_;
        V = V_;
        K = K_;
        top_p = top_p_;
        inv_temp = inv_temp_;

        logitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_gm), static_cast<uint64_t>(B) * V);
        outIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_idx_gm), static_cast<uint64_t>(B) * K);
        outProbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_prob_gm), static_cast<uint64_t>(B) * K);

        pipe.InitBuffer(xBuf, kTileV * sizeof(float));
        pipe.InitBuffer(tmpBuf, kTileV * sizeof(float));
        pipe.InitBuffer(workBuf, kTileV * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(scalarBuf, 16 * sizeof(float));
        pipe.InitBuffer(outIdxBuf, kMaxK * sizeof(int32_t));
        pipe.InitBuffer(outProbBuf, kMaxK * sizeof(float));
    }

    __aicore__ inline bool Better(float v1, int32_t i1, float v2, int32_t i2) const {
        return (v1 > v2) || (v1 == v2 && i1 < i2);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> xLocal = xBuf.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
        LocalTensor<float> workLocal = workBuf.Get<float>();
        LocalTensor<float> redLocal = redBuf.Get<float>();
        LocalTensor<float> sLocal = scalarBuf.Get<float>();
        LocalTensor<int32_t> outIdxLocal = outIdxBuf.Get<int32_t>();
        LocalTensor<float> outProbLocal = outProbBuf.Get<float>();

        for (int32_t b = coreIdx; b < B; b += coreNum) {
            const uint64_t rowOff = static_cast<uint64_t>(b) * V;
            float row_max = kNegInf;
            float row_sum = 0.0f;

            float top_val[kMaxK];
            int32_t top_idx[kMaxK];
            int32_t top_cnt = 0;
            for (int32_t i = 0; i < K; ++i) {
                top_val[i] = kNegInf;
                top_idx[i] = 0x7fffffff;
            }

            for (int32_t off = 0; off < V; off += kTileV) {
                int32_t len = (V - off < kTileV) ? (V - off) : kTileV;
                int32_t alignedLen = ((len + 7) / 8) * 8;

                DataCopyExtParams cpIn{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padIn{true, 0, static_cast<uint8_t>(alignedLen - len), kNegInf};
                DataCopyPad(xLocal, logitsGm[rowOff + off], cpIn, padIn);
                PipeBarrier<PIPE_ALL>();

                if (alignedLen > len) {
                    for (int32_t p = len; p < alignedLen; ++p) {
                        xLocal.SetValue(p, kNegInf);
                    }
                    PipeBarrier<PIPE_ALL>();
                }

                Muls(xLocal, xLocal, inv_temp, alignedLen);
                PipeBarrier<PIPE_V>();
                if (alignedLen > len) {
                    for (int32_t p = len; p < alignedLen; ++p) {
                        xLocal.SetValue(p, kNegInf);
                    }
                    PipeBarrier<PIPE_ALL>();
                }

                ReduceMax(redLocal, xLocal, workLocal, alignedLen, true);
                PipeBarrier<PIPE_ALL>();
                float tile_max = redLocal.GetValue(0);
                uint32_t max_pos = redLocal.ReinterpretCast<uint32_t>().GetValue(1);

                float new_max = (off == 0 || tile_max > row_max) ? tile_max : row_max;
                Adds(tmpLocal, xLocal, -new_max, alignedLen);
                PipeBarrier<PIPE_V>();
                Exp(tmpLocal, tmpLocal, alignedLen);
                PipeBarrier<PIPE_V>();
                if (alignedLen > len) {
                    for (int32_t p = len; p < alignedLen; ++p) {
                        tmpLocal.SetValue(p, 0.0f);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                ReduceSum(redLocal, tmpLocal, workLocal, alignedLen);
                PipeBarrier<PIPE_ALL>();
                float tile_sum = redLocal.GetValue(0);

                if (off == 0) {
                    row_sum = tile_sum;
                } else {
                    float scale = 1.0f;
                    if (new_max > row_max) {
                        sLocal.SetValue(0, row_max - new_max);
                        PipeBarrier<PIPE_ALL>();
                        Exp(sLocal, sLocal, 8);
                        PipeBarrier<PIPE_ALL>();
                        scale = sLocal.GetValue(0);
                    }
                    row_sum = row_sum * scale + tile_sum;
                }
                row_max = new_max;

                // Streaming Top-K extraction with tile-max early exit (-INFINITY sentinel safe for all finite logits)
                float cur_val = tile_max;
                int32_t cur_pos = static_cast<int32_t>(max_pos);
                int32_t extracted = 0;
                while (extracted < len) {
                    if (cur_val == kNegInf) {
                        if (top_cnt >= K && !Better(kNegInf, off, top_val[K - 1], top_idx[K - 1])) {
                            break;
                        }
                        for (int32_t p = 0; p < len; ++p) {
                            int32_t g_idx = off + p;
                            bool already = false;
                            for (int32_t t = 0; t < top_cnt; ++t) {
                                if (top_idx[t] == g_idx) {
                                    already = true;
                                    break;
                                }
                            }
                            if (already) continue;
                            if (top_cnt >= K && !Better(kNegInf, g_idx, top_val[K - 1], top_idx[K - 1])) {
                                break;
                            }
                            int32_t ins = (top_cnt < K) ? top_cnt : (K - 1);
                            if (top_cnt < K) {
                                top_cnt++;
                            }
                            while (ins > 0 && Better(kNegInf, g_idx, top_val[ins - 1], top_idx[ins - 1])) {
                                top_val[ins] = top_val[ins - 1];
                                top_idx[ins] = top_idx[ins - 1];
                                --ins;
                            }
                            top_val[ins] = kNegInf;
                            top_idx[ins] = g_idx;
                        }
                        break;
                    }
                    int32_t g_idx = off + cur_pos;
                    if (top_cnt >= K && !Better(cur_val, g_idx, top_val[K - 1], top_idx[K - 1])) {
                        break;
                    }
                    int32_t ins = (top_cnt < K) ? top_cnt : (K - 1);
                    if (top_cnt < K) {
                        top_cnt++;
                    }
                    while (ins > 0 && Better(cur_val, g_idx, top_val[ins - 1], top_idx[ins - 1])) {
                        top_val[ins] = top_val[ins - 1];
                        top_idx[ins] = top_idx[ins - 1];
                        --ins;
                    }
                    top_val[ins] = cur_val;
                    top_idx[ins] = g_idx;

                    xLocal.SetValue(cur_pos, kNegInf);
                    PipeBarrier<PIPE_ALL>();
                    extracted++;
                    if (extracted >= len) break;

                    ReduceMax(redLocal, xLocal, workLocal, alignedLen, true);
                    PipeBarrier<PIPE_ALL>();
                    cur_val = redLocal.GetValue(0);
                    cur_pos = static_cast<int32_t>(redLocal.ReinterpretCast<uint32_t>().GetValue(1));
                }
            }

            int32_t kAligned = ((K + 7) / 8) * 8;
            for (int32_t j = 0; j < K; ++j) {
                float diff = (top_val[j] == kNegInf) ? -1000.0f : (top_val[j] - row_max);
                outProbLocal.SetValue(j, diff);
                outIdxLocal.SetValue(j, top_idx[j]);
            }
            for (int32_t j = K; j < kAligned; ++j) {
                outProbLocal.SetValue(j, -1000.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Exp(outProbLocal, outProbLocal, kAligned);
            PipeBarrier<PIPE_V>();
            Muls(outProbLocal, outProbLocal, 1.0f / row_sum, kAligned);
            PipeBarrier<PIPE_ALL>();

            float cum = 0.0f;
            float kept_sum = 0.0f;
            for (int32_t j = 0; j < K; ++j) {
                float p = outProbLocal.GetValue(j);
                if (j == 0 || cum < top_p) {
                    kept_sum += p;
                } else {
                    outProbLocal.SetValue(j, 0.0f);
                }
                cum += p;
            }
            float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
            for (int32_t j = 0; j < K; ++j) {
                outProbLocal.SetValue(j, outProbLocal.GetValue(j) * inv_kept);
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams cpOut{1, static_cast<uint32_t>(K * sizeof(float)), 0, 0, 0};
            DataCopyPad(outIdxGm[static_cast<uint64_t>(b) * K], outIdxLocal, cpOut);
            DataCopyPad(outProbGm[static_cast<uint64_t>(b) * K], outProbLocal, cpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf, tmpBuf, workBuf, redBuf, scalarBuf, outIdxBuf, outProbBuf;
    GlobalTensor<float> logitsGm, outProbGm;
    GlobalTensor<int32_t> outIdxGm;
    int32_t B, V, K;
    float top_p, inv_temp;
};

}  // namespace

extern "C" __global__ __aicore__ void topk_nucleus_sampling_kernel(
    GM_ADDR logits_gm, GM_ADDR out_idx_gm, GM_ADDR out_prob_gm,
    int32_t B, int32_t V, int32_t K, float top_p, float inv_temp) {
    TopkNucleusSamplingKernel op;
    op.Init(logits_gm, out_idx_gm, out_prob_gm, B, V, K, top_p, inv_temp);
    op.Process();
}

void launch_topk_nucleus_sampling(
    uint32_t blockDim, void* stream,
    void* logits, void* out_idx, void* out_prob,
    int32_t B, int32_t V, int32_t K, float top_p, float inv_temp) {
    topk_nucleus_sampling_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(logits),
        reinterpret_cast<uint8_t*>(out_idx),
        reinterpret_cast<uint8_t*>(out_prob),
        B, V, K, top_p, inv_temp);
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>
#include <tuple>

void launch_topk_nucleus_sampling(
    uint32_t blockDim, void* stream,
    void* logits, void* out_idx, void* out_prob,
    int32_t B, int32_t V, int32_t K, float top_p, float inv_temp);

std::tuple<at::Tensor, at::Tensor> topk_nucleus_sampling_filter(
    at::Tensor logits, int64_t top_k, double top_p, double temperature) {
    TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == at::ScalarType::Float,
                "logits must be 2D float32 tensor [B, V]");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    int32_t K = static_cast<int32_t>(top_k);
    TORCH_CHECK(K >= 1 && K <= 64 && K <= V, "top_k must be in [1, min(64, V)]");
    TORCH_CHECK(temperature > 0.0, "temperature must be > 0");
    TORCH_CHECK(top_p > 0.0 && top_p <= 1.0, "top_p must be in (0, 1]");

    auto opts_i = logits.options().dtype(at::ScalarType::Int);
    auto opts_f = logits.options().dtype(at::ScalarType::Float);
    at::Tensor out_idx = at::empty({B, K}, opts_i);
    at::Tensor out_prob = at::empty({B, K}, opts_f);
    if (B == 0) {
        return std::make_tuple(out_idx, out_prob);
    }

    at::Tensor logits_c = logits.contiguous();
    void* lg_ptr = logits_c.data_ptr();
    void* oi_ptr = out_idx.data_ptr();
    void* op_ptr = out_prob.data_ptr();
    float tp_f = static_cast<float>(top_p);
    float inv_t = static_cast<float>(1.0 / temperature);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_topk_nucleus_sampling_filter");
    cmd.SetCustomHandler([stream, lg_ptr, oi_ptr, op_ptr, B, V, K, tp_f, inv_t]() -> int {
        int64_t aiv_num = 40;
        aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
        uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
        if (static_cast<uint32_t>(B) < block_num) block_num = static_cast<uint32_t>(B);
        launch_topk_nucleus_sampling(block_num, stream, lg_ptr, oi_ptr, op_ptr, B, V, K, tp_f, inv_t);
        return 0;
    });
    cmd.Run();
    return std::make_tuple(out_idx, out_prob);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("topk_nucleus_sampling_filter", &topk_nucleus_sampling_filter,
          "Ascend C Fused Softmax + Top-K + Nucleus (Top-P) Sampling Filter");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def topk_nucleus_sampling_filter(
    logits: torch.Tensor,
    top_k: int = 32,
    top_p: float = 0.9,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.topk_nucleus_sampling_filter(
        logits.contiguous(), int(top_k), float(top_p), float(temperature)
    )
SOL_EOF

bash /workspace/build.sh
python3 /workspace/dev_bench.py
