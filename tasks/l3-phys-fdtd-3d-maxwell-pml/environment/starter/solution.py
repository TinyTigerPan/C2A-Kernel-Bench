import torch

def fdtd_3d_maxwell_pml(
    Ex: torch.Tensor, Ey: torch.Tensor, Ez: torch.Tensor,
    Hx: torch.Tensor, Hy: torch.Tensor, Hz: torch.Tensor,
    ca_e: torch.Tensor, cb_e: torch.Tensor,
    da_h: torch.Tensor, db_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
