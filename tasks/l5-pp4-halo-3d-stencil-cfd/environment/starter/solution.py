import torch

def pp4_halo_3d_stencil_cfd(
    u_local: torch.Tensor,
    weights: torch.Tensor,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
