import torch

def pointnet_fps_ballquery(
    xyz: torch.Tensor,
    n_sample: int,
    radius: float,
    max_nbr: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
