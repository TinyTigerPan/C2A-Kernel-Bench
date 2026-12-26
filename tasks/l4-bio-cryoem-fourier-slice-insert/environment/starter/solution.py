import torch

def cryoem_fourier_slice_insert(
    vol_re: torch.Tensor,
    vol_im: torch.Tensor,
    rot_mats: torch.Tensor,
    ctf: torch.Tensor,
    kb_alpha: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
