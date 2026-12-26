"""Implement your Ascend C operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def muse_spark_mul_tanh_soft_cap(
    out: torch.Tensor,
    inp: torch.Tensor,
    multiplier: float,
    soft_cap_temp: float,
) -> None:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
