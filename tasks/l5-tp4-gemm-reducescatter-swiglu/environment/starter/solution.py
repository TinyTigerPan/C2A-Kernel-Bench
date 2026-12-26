import torch

def tp4_gemm_reducescatter_rms(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    res_shard: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
