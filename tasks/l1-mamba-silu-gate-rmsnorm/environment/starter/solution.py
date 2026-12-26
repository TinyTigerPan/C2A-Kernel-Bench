import torch

def mamba_silu_gate_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    group_size: int,
    norm_before_gate: bool = True,
    eps: float = 1e-6,
) -> None:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
