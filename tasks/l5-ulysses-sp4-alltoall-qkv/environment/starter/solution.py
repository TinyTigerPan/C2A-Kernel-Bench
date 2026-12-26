import torch

def ulysses_sp4_alltoall_qkv(
    x_local: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
