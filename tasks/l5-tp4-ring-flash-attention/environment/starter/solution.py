import torch

def tp4_ring_flash_attention(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    sm_scale: float | None = None,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
