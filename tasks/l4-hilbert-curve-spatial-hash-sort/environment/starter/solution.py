import torch

def hilbert_curve_spatial_hash(
    points: torch.Tensor, aabb_min: torch.Tensor, aabb_max: torch.Tensor, bits: int = 20) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
