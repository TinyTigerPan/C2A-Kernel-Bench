import torch

def triangle_mul_outgoing(
    a_proj: torch.Tensor,
    a_gate: torch.Tensor,
    b_proj: torch.Tensor,
    b_gate: torch.Tensor,
    out_gate: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
