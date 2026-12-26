"""Implement your Ascend C operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def topk_nucleus_sampling_filter(
    logits: torch.Tensor,
    top_k: int = 32,
    top_p: float = 0.9,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
