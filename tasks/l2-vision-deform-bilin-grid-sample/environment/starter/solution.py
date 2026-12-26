"""Implement your Ascend C operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def deform_bilinear_grid_sample(
    feat: torch.Tensor,
    grid: torch.Tensor,
    attn_weights: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
