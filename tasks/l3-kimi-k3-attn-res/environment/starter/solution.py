import torch

def kimi_k3_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    output: torch.Tensor,
    num_blocks: int,
    block_write_idx: int = -1,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
) -> None:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
