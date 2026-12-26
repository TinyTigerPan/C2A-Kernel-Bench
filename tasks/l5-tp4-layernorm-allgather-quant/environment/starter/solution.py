import torch


def tp4_layernorm_allgather_quant(
    x_local: torch.Tensor,
    residual_local: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
