import torch
import torch_npu  # noqa: F401


def black_scholes_greeks(
    S: torch.Tensor,
    K: torch.Tensor,
    T: torch.Tensor,
    r: torch.Tensor,
    sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build and invoke custom Ascend C kernel in c2a_ext")
