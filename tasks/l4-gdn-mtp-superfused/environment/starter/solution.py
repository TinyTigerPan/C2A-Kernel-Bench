"""Implement your Ascend C operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def gdn_decode_16bit(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    H: int,
    HV: int,
    scale: float,
    norm_eps: float,
    use_sigmoid_gate: bool,
) -> None:
    raise NotImplementedError("Build your Ascend C kernel with build.sh and call c2a_ext here.")
