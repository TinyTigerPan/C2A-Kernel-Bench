import torch

def w8a8_blockwise_fp8_gemm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
