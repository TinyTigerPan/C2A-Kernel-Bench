import torch

def dft_eri_rys_quadrature(
    sh_centers: torch.Tensor,
    sh_alpha: torch.Tensor,
    sh_coeff: torch.Tensor,
    quartets: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
