#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean 2-stage Ascend C Oracle baseline for MoE Align Block Size:
// Stage 1 (1 core): UB-chunked histogram + exclusive prefix sum + expert_ids write.
// Stage 2 (multi-core expert-parallel): each core populates its experts' contiguous
// aligned ranges in sorted_token_ids via DataCopyPad (zero cache-coherency hazards).
// Leaves large optimization headroom (multi-core parallel histogram, vector Compare/GatherMask).
constexpr int32_t CHUNK = 1024;
constexpr int32_t MAX_EXPERTS = 512;

class MoeAlignPhase1 {
public:
    __aicore__ inline MoeAlignPhase1() {}
    __aicore__ inline void Init(
        GM_ADDR topk_ids, GM_ADDR expert_ids, GM_ADDR num_tokens_post_pad, GM_ADDR cumsum_ws,
        int32_t numel, int32_t num_experts, int32_t block_size, int32_t max_num_m_blocks) {
        this->numel = numel;
        this->numExperts = num_experts;
        this->blockSize = block_size;
        this->maxMBlocks = max_num_m_blocks;
        if (numel > 0) {
            tkGm.SetGlobalBuffer((__gm__ int32_t*)topk_ids, numel);
        }
        expGm.SetGlobalBuffer((__gm__ int32_t*)expert_ids, max_num_m_blocks);
        totGm.SetGlobalBuffer((__gm__ int32_t*)num_tokens_post_pad, 1);
        csGm.SetGlobalBuffer((__gm__ int32_t*)cumsum_ws, num_experts + 1);

        pipe.InitBuffer(inBuf, CHUNK * sizeof(int32_t));
        pipe.InitBuffer(outBuf, CHUNK * sizeof(int32_t));
        pipe.InitBuffer(cntBuf, (MAX_EXPERTS + 16) * sizeof(int32_t));
        pipe.InitBuffer(csBuf, (MAX_EXPERTS + 16) * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        LocalTensor<int32_t> inT = inBuf.Get<int32_t>();
        LocalTensor<int32_t> outT = outBuf.Get<int32_t>();
        LocalTensor<int32_t> cntT = cntBuf.Get<int32_t>();
        LocalTensor<int32_t> csT = csBuf.Get<int32_t>();

        Duplicate(cntT, 0, MAX_EXPERTS + 16);
        PipeBarrier<PIPE_ALL>();

        // 1. Histogram over topk_ids in UB chunks
        for (int32_t off = 0; off < numel; off += CHUNK) {
            int32_t len = (numel - off) < CHUNK ? (numel - off) : CHUNK;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> pp{false, 0, 0, 0};
            DataCopyPad(inT, tkGm[off], cp, pp);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < len; ++i) {
                int32_t e = inT.GetValue(i);
                if (e >= 0 && e < numExperts) {
                    cntT.SetValue(e, cntT.GetValue(e) + 1);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }

        // 2. Exclusive prefix sum of block-aligned counts
        int32_t running = 0;
        csT.SetValue(0, 0);
        for (int32_t e = 0; e < numExperts; ++e) {
            int32_t c = cntT.GetValue(e);
            int32_t pad = ((c + blockSize - 1) / blockSize) * blockSize;
            running += pad;
            csT.SetValue(e + 1, running);
        }
        PipeBarrier<PIPE_ALL>();

        // Write cumsum workspace to GM
        {
            DataCopyExtParams cp{1, static_cast<uint32_t>((numExperts + 1) * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(csGm[0], csT, cp);
        }
        // Write total num_tokens_post_pad
        outT.SetValue(0, running);
        PipeBarrier<PIPE_ALL>();
        {
            DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(totGm[0], outT, cp);
        }
        PipeBarrier<PIPE_ALL>();

        // 3. Populate expert_ids in UB chunks
        int32_t curE = 0;
        int32_t totalBlocks = running / blockSize;
        for (int32_t off = 0; off < maxMBlocks; off += CHUNK) {
            int32_t len = (maxMBlocks - off) < CHUNK ? (maxMBlocks - off) : CHUNK;
            for (int32_t i = 0; i < len; ++i) {
                int32_t b = off + i;
                if (b >= totalBlocks) {
                    outT.SetValue(i, -1);
                } else {
                    int32_t tokPos = b * blockSize;
                    while (curE < numExperts && tokPos >= csT.GetValue(curE + 1)) {
                        ++curE;
                    }
                    outT.SetValue(i, curE);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(expGm[off], outT, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf, cntBuf, csBuf;
    GlobalTensor<int32_t> tkGm, expGm, totGm, csGm;
    int32_t numel, numExperts, blockSize, maxMBlocks;
};

class MoeAlignPhase2 {
public:
    __aicore__ inline MoeAlignPhase2() {}
    __aicore__ inline void Init(
        GM_ADDR topk_ids, GM_ADDR sorted_token_ids, GM_ADDR cumsum_ws,
        int32_t numel, int32_t num_experts, int32_t max_num_tokens_padded) {
        this->numel = numel;
        this->numExperts = num_experts;
        this->maxPad = max_num_tokens_padded;
        if (numel > 0) {
            tkGm.SetGlobalBuffer((__gm__ int32_t*)topk_ids, numel);
        }
        sortedGm.SetGlobalBuffer((__gm__ int32_t*)sorted_token_ids, max_num_tokens_padded);
        csGm.SetGlobalBuffer((__gm__ int32_t*)cumsum_ws, num_experts + 1);

        pipe.InitBuffer(inBuf, CHUNK * sizeof(int32_t));
        pipe.InitBuffer(outBuf, CHUNK * sizeof(int32_t));
        pipe.InitBuffer(csBuf, (MAX_EXPERTS + 16) * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        LocalTensor<int32_t> inT = inBuf.Get<int32_t>();
        LocalTensor<int32_t> outT = outBuf.Get<int32_t>();
        LocalTensor<int32_t> csT = csBuf.Get<int32_t>();

        // Load cumsum array into UB
        {
            DataCopyExtParams cp{1, static_cast<uint32_t>((numExperts + 1) * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> pp{false, 0, 0, 0};
            DataCopyPad(csT, csGm[0], cp, pp);
            PipeBarrier<PIPE_ALL>();
        }

        // 1. Each core populates its assigned experts' contiguous padded ranges
        for (int32_t e = coreIdx; e < numExperts; e += coreNum) {
            int32_t startPos = csT.GetValue(e);
            int32_t endPos = csT.GetValue(e + 1);
            if (startPos >= endPos) continue;

            int32_t writePos = startPos;
            int32_t bufCnt = 0;
            for (int32_t off = 0; off < numel; off += CHUNK) {
                int32_t len = (numel - off) < CHUNK ? (numel - off) : CHUNK;
                DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0, 0};
                DataCopyPadExtParams<int32_t> pp{false, 0, 0, 0};
                DataCopyPad(inT, tkGm[off], cp, pp);
                PipeBarrier<PIPE_ALL>();
                for (int32_t i = 0; i < len; ++i) {
                    if (inT.GetValue(i) == e) {
                        outT.SetValue(bufCnt++, off + i);
                        if (bufCnt == CHUNK) {
                            PipeBarrier<PIPE_ALL>();
                            DataCopyExtParams wcp{1, static_cast<uint32_t>(CHUNK * sizeof(int32_t)), 0, 0, 0};
                            DataCopyPad(sortedGm[writePos], outT, wcp);
                            PipeBarrier<PIPE_ALL>();
                            writePos += CHUNK;
                            bufCnt = 0;
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
            // Pad remaining slots in [writePos + bufCnt, endPos) with sentinel numel
            while (writePos + bufCnt < endPos) {
                outT.SetValue(bufCnt++, numel);
                if (bufCnt == CHUNK) {
                    PipeBarrier<PIPE_ALL>();
                    DataCopyExtParams wcp{1, static_cast<uint32_t>(CHUNK * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(sortedGm[writePos], outT, wcp);
                    PipeBarrier<PIPE_ALL>();
                    writePos += CHUNK;
                    bufCnt = 0;
                }
            }
            if (bufCnt > 0) {
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams wcp{1, static_cast<uint32_t>(bufCnt * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(sortedGm[writePos], outT, wcp);
                PipeBarrier<PIPE_ALL>();
            }
        }

        // 2. Fill trailing [totalPostPad, maxPad) with sentinel numel across cores
        int32_t totalPostPad = csT.GetValue(numExperts);
        int32_t tailLen = maxPad - totalPostPad;
        if (tailLen > 0) {
            Duplicate(outT, numel, CHUNK);
            PipeBarrier<PIPE_ALL>();
            int32_t numChunks = (tailLen + CHUNK - 1) / CHUNK;
            for (int32_t c = coreIdx; c < numChunks; c += coreNum) {
                int32_t off = totalPostPad + c * CHUNK;
                int32_t len = (maxPad - off) < CHUNK ? (maxPad - off) : CHUNK;
                DataCopyExtParams wcp{1, static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(sortedGm[off], outT, wcp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf, csBuf;
    GlobalTensor<int32_t> tkGm, sortedGm, csGm;
    int32_t numel, numExperts, maxPad;
};

extern "C" __global__ __aicore__ void moe_align_phase1_kernel(
    GM_ADDR topk_ids, GM_ADDR expert_ids, GM_ADDR num_tokens_post_pad, GM_ADDR cumsum_ws,
    int32_t numel, int32_t num_experts, int32_t block_size, int32_t max_num_m_blocks) {
    MoeAlignPhase1 op;
    op.Init(topk_ids, expert_ids, num_tokens_post_pad, cumsum_ws, numel, num_experts, block_size, max_num_m_blocks);
    op.Process();
}

extern "C" __global__ __aicore__ void moe_align_phase2_kernel(
    GM_ADDR topk_ids, GM_ADDR sorted_token_ids, GM_ADDR cumsum_ws,
    int32_t numel, int32_t num_experts, int32_t max_num_tokens_padded) {
    MoeAlignPhase2 op;
    op.Init(topk_ids, sorted_token_ids, cumsum_ws, numel, num_experts, max_num_tokens_padded);
    op.Process();
}

void launch_moe_align_block_size(
    uint32_t blockDim, void* stream,
    void* topk_ids, void* sorted_token_ids, void* expert_ids,
    void* num_tokens_post_pad, void* cumsum_ws,
    int32_t numel, int32_t num_experts, int32_t block_size,
    int32_t max_num_tokens_padded, int32_t max_num_m_blocks) {
    moe_align_phase1_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(topk_ids), reinterpret_cast<uint8_t*>(expert_ids),
        reinterpret_cast<uint8_t*>(num_tokens_post_pad), reinterpret_cast<uint8_t*>(cumsum_ws),
        numel, num_experts, block_size, max_num_m_blocks);
    moe_align_phase2_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(topk_ids), reinterpret_cast<uint8_t*>(sorted_token_ids),
        reinterpret_cast<uint8_t*>(cumsum_ws),
        numel, num_experts, max_num_tokens_padded);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    c2a_ext.moe_align_block_size(
        topk_ids, int(num_experts), int(block_size),
        sorted_token_ids, expert_ids, num_tokens_post_pad,
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
