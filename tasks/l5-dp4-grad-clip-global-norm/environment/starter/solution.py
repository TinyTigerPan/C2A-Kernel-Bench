import torch

def dp4_grad_clip_global_norm(
    grad_shard: torch.Tensor,
    max_norm: float = 1.0,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
