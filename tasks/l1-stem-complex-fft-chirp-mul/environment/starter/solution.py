import torch

def complex_matched_filter_power(
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    h_re: torch.Tensor,
    h_im: torch.Tensor,
    window: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
