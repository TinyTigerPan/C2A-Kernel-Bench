import torch

def sph_fluid_wendland_c2(
    pos: torch.Tensor,
    vel: torch.Tensor,
    mass: torch.Tensor,
    nbr_idx: torch.Tensor,
    h: float,
    rho0: float,
    c0: float,
    gamma_eos: float,
    alpha_visc: float,
):
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
