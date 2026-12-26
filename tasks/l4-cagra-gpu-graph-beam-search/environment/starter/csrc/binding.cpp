#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_cagra_beam_search(
    uint32_t blockDim, void* stream,
    void* queries, void* dataset, void* graph, void* seeds,
    void* out_ids, void* out_dists,
    int32_t Q, int32_t N, int32_t D, int32_t deg,
    int32_t topk, int32_t beam_w, int32_t max_iters);

std::tuple<torch::Tensor, torch::Tensor> cagra_graph_beam_search_op(
    torch::Tensor queries,
    torch::Tensor dataset,
    torch::Tensor graph,
    torch::Tensor seeds,
    int64_t topk,
    int64_t beam_w,
    int64_t max_iters) {
    int32_t Q = static_cast<int32_t>(queries.size(0));
    int32_t D = static_cast<int32_t>(queries.size(1));
    int32_t N = static_cast<int32_t>(dataset.size(0));
    int32_t deg = static_cast<int32_t>(graph.size(1));
    auto out_ids = torch::empty({Q, topk}, seeds.options());
    auto out_dists = torch::empty({Q, topk}, queries.options());
    if (Q == 0) return {out_ids, out_dists};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(Q, 40));
    launch_cagra_beam_search(
        blockDim, stream,
        queries.data_ptr(), dataset.data_ptr(), graph.data_ptr(), seeds.data_ptr(),
        out_ids.data_ptr(), out_dists.data_ptr(),
        Q, N, D, deg, static_cast<int32_t>(topk),
        static_cast<int32_t>(beam_w), static_cast<int32_t>(max_iters));
    return {out_ids, out_dists};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("cagra_graph_beam_search", &cagra_graph_beam_search_op, "CAGRA Graph Beam Search Ascend C");
}
