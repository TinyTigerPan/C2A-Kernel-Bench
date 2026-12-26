import torch

def cufinufft_es_spread_3d(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    c_re: torch.Tensor,
    c_im: torch.Tensor,
    N: int,
    beta: float,
    w: int,
):
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
