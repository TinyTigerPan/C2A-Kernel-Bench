import torch

def tp4_allgather_gemm_swiglu(
    x_shard: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C + HCCL extension (bash build.sh) and wire it here.")
