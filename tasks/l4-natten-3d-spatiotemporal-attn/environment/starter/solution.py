import torch

def natten_3d_spatiotemporal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rpb: torch.Tensor,
    kt: int,
    kh: int,
    kw: int,
    sm_scale: float | None = None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
