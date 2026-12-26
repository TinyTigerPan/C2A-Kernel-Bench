import torch

def sgm_8dir_stereo_cost_dp(
    cost_vol: torch.Tensor,
    p1: float,
    p2: float,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
