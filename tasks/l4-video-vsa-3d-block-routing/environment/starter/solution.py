import torch

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, topk_cuboids: int = 8) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
