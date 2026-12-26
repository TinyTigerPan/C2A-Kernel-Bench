import torch

def shake_bond_constraints(
    pos_old: torch.Tensor,
    pos_unconstrained: torch.Tensor,
    inv_mass: torch.Tensor,
    bond_pairs: torch.Tensor,
    bond_len_sq: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
