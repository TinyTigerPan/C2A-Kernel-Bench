import torch
import torch_npu  # noqa: F401


def fused_cross_entropy_zloss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build and invoke custom Ascend C kernel in c2a_ext")
