import torch

def hashgrid_encode(
    coords: torch.Tensor,
    embeddings: torch.Tensor,
    resolutions: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
