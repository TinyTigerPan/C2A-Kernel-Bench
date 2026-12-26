import torch

def se3_ipa(
    R: torch.Tensor, t: torch.Tensor,
    q_s: torch.Tensor, k_s: torch.Tensor, v_s: torch.Tensor,
    q_p: torch.Tensor, k_p: torch.Tensor, v_p: torch.Tensor,
    pair_bias: torch.Tensor, gamma: torch.Tensor,
    w_L: float = 0.5773502691896257,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
