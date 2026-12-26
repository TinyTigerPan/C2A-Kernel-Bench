import torch

def pme_bspline_spread(
    coords: torch.Tensor,
    charges: torch.Tensor,
    grid_size: int = 32,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
