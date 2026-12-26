import torch

def sp4_mamba2_state_pass(
    y_local: torch.Tensor,
    C_local: torch.Tensor,
    dA_cumsum_local: torch.Tensor,
    chunk_state_local: torch.Tensor,
    chunk_decay_local: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
