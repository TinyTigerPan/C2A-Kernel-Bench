import torch

def ep4_moe_a2a_grouped_gemm(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    num_experts: int,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
