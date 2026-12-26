import torch

def dit_adaln_modulate(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate_msa: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
