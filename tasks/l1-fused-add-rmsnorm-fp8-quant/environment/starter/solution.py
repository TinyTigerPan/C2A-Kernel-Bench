import torch

def fused_add_rmsnorm_int8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
