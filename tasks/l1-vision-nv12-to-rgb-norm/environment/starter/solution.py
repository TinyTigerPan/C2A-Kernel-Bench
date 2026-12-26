import torch

def nv12_to_rgb_norm(
    y_plane: torch.Tensor,
    uv_plane: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
