"""Implement your Ascend C operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def batched_jacobi_9pt_residual(
    u: torch.Tensor,
    rhs: torch.Tensor,
    omega: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
