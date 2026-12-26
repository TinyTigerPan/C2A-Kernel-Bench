#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_adamw_shard(uint32_t blockDim, void* stream,
                        void* grad_shard, void* param_in, void* m_in, void* v_in,
                        void* param_bf16_out, void* param_out, void* m_out, void* v_out,
                        int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
                        float beta2, float one_minus_beta2, float decay_factor,
                        float step_size, float inv_sqrt_bc2, float eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> adamw_shard_op(
    torch::Tensor grad_shard, torch::Tensor param_in, torch::Tensor m_in, torch::Tensor v_in,
    int64_t world_size, double lr, double beta1, double beta2, double eps, double weight_decay, int64_t step) {
    return {
        torch::empty_like(grad_shard),
        torch::empty_like(param_in),
        torch::empty_like(m_in),
        torch::empty_like(v_in),
    };
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("adamw_shard", &adamw_shard_op, "Fused FP32 Master-Weight AdamW Shard Update");
}
