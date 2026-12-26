import torch

def raft_4d_cost_volume_corr(
    fmap1: torch.Tensor,
    fmap2_pyr0: torch.Tensor,
    fmap2_pyr1: torch.Tensor,
    fmap2_pyr2: torch.Tensor,
    fmap2_pyr3: torch.Tensor,
    coords: torch.Tensor,
    radius: int = 4,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
