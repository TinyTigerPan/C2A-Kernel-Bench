"""Implement your Ascend C operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def qwen4_exp_hc_up_gate_mix(
    out: torch.Tensor,
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
) -> None:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
