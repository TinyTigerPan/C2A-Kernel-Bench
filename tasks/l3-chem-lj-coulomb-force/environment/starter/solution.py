import torch

def lj_coulomb_force(
    pos: torch.Tensor,
    charges: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: torch.Tensor,
    nbr_idx: torch.Tensor,
    box: torch.Tensor,
    rcut: float = 1.0,
    k_rf: float = 0.483,
    c_rf: float = 1.483,
    coulomb_const: float = 138.935456,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
