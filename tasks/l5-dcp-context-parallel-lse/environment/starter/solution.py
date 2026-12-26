import torch

def dcp_context_parallel_lse(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
