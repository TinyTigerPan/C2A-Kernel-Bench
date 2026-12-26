import torch

def lbm_d3q19_collide_stream(
    f_in: torch.Tensor,
    solid: torch.Tensor,
    omega: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
