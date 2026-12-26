#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_mla_paged_decode_absorbed(
    uint32_t blockDim, void* stream,
    void* q_nope, void* q_pe, void* ckv_cache, void* kpe_cache,
    void* page_table, void* seq_lens, void* out,
    int64_t B, int64_t H, int64_t num_pages, int64_t page_size, int64_t max_pages,
    int32_t h_blk, float sm_scale);

torch::Tensor mla_paged_decode_absorbed_op(
    torch::Tensor q_nope,
    torch::Tensor q_pe,
    torch::Tensor ckv_cache,
    torch::Tensor kpe_cache,
    torch::Tensor page_table,
    torch::Tensor seq_lens,
    double sm_scale) {
    auto qn = q_nope.contiguous();
    auto qp = q_pe.contiguous();
    auto ck = ckv_cache.contiguous();
    auto kp = kpe_cache.contiguous();
    auto pt = page_table.to(torch::kInt32).contiguous();
    auto sl = seq_lens.to(torch::kInt32).contiguous();

    int64_t B = qn.size(0);
    int64_t H = qn.size(1);
    int64_t num_pages = ck.size(0);
    int64_t page_size = ck.size(1);
    int64_t max_pages = pt.size(1);

    auto out = torch::empty({B, H, 512}, qn.options());
    if (B == 0 || H == 0) return out;

    int32_t h_blk = 8;
    if (H < 8) h_blk = static_cast<int32_t>(H);
    else if ((B * ((H + 7) / 8)) < 32 && H >= 4) h_blk = 4;

    int64_t total_work = B * ((H + h_blk - 1) / h_blk);
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_work, 40));
    auto stream = c10_npu::getCurrentNPUStream().stream();

    launch_mla_paged_decode_absorbed(
        blockDim, stream,
        qn.data_ptr(), qp.data_ptr(), ck.data_ptr(), kp.data_ptr(),
        pt.data_ptr(), sl.data_ptr(), out.data_ptr(),
        B, H, num_pages, page_size, max_pages, h_blk, static_cast<float>(sm_scale));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("mla_paged_decode_absorbed", &mla_paged_decode_absorbed_op, "Absorbed MLA Paged Decode Ascend C");
}
