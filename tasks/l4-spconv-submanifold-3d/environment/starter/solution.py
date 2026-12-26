import torch

def spconv_submanifold_3d(
    features: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    neighbor_idx: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
