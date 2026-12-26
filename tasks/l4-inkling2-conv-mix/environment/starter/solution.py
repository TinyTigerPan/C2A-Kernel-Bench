import torch

def inkling2_conv_mix(
    x: torch.Tensor,
    cache: torch.Tensor,
    conv_weight: torch.Tensor,
    positions: torch.Tensor,
    seq_idx: torch.Tensor,
    slots: torch.Tensor,
    block_table: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    conv_scale: float,
    residual: torch.Tensor | None,
    addend: torch.Tensor | None,
    conv_out: torch.Tensor,
    stack: torch.Tensor,
    last: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float,
    norm_eps: float,
    out: torch.Tensor,
) -> None:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
