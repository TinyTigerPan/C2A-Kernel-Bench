import torch

def rans_batched_entropy_decode(
    stream_bytes: torch.Tensor, init_state: torch.Tensor,
    stream_pos: torch.Tensor, cdf: torch.Tensor, n_syms: int) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
