import torch

def flex_block_mask_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
    alibi_slopes: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
