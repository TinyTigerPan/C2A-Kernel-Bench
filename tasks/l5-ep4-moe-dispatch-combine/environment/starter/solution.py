import torch

def ep4_moe_dispatch_combine(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_w_scale: torch.Tensor,
    expert_w_bias: torch.Tensor,
    num_experts: int,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
