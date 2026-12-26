import torch

def deepseek_v4_qnorm_rope_kv(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-6,
    cache_block_size: int = 64,
    apply_q_norm: bool = True,
) -> None:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
