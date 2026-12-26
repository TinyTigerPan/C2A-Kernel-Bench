import torch

def tp4_fused_moe_ar_norm(
    expert_partial: torch.Tensor,
    topk_weights: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
