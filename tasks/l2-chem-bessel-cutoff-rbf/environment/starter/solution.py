import torch

def bessel_cutoff_rbf(
    pos: torch.Tensor,
    edge_index: torch.Tensor,
    r_cut: float = 5.0,
    n_rbf: int = 8,
    p: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
