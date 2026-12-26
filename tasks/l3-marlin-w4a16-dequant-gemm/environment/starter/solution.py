import torch

def marlin_w4a16_dequant_gemm(
    x: torch.Tensor,
    w_q4: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
