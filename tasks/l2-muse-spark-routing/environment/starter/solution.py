"""Implement your Ascend C operator wrapper here."""
from typing import Optional
import torch
import torch_npu  # noqa: F401


def muse_spark_routing(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    multiplier: float,
    route_scale: float,
    division_eps: float,
    is_padding: Optional[torch.Tensor] = None,
) -> None:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
