import torch

def hdrnet_bilateral_grid_slice(
    grid: torch.Tensor,
    guide: torch.Tensor,
    img: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
