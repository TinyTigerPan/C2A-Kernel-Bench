import torch

def eikonal_redblack_3d(
    T_init: torch.Tensor,
    slowness: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
