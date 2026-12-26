import torch

def video_softmax_splat_warp(
    img: torch.Tensor,
    flow: torch.Tensor,
    metric: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
