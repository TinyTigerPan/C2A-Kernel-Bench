import torch

def sar_backprojection(
    pulses_re: torch.Tensor,
    pulses_im: torch.Tensor,
    plat_pos: torch.Tensor,
    img_x: torch.Tensor,
    img_y: torch.Tensor,
    r0: float,
    dr: float,
    k_phase: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
