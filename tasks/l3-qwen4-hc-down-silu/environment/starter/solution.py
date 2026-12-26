import torch

def qwen4_hc_down_silu(
    lowrank: torch.Tensor,
    inj_out: torch.Tensor,
    xn: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
