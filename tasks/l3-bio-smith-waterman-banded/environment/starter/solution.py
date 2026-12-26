import torch

def smith_waterman_banded(
    query: torch.Tensor,
    target: torch.Tensor,
    match_score: int = 2,
    mismatch_pen: int = -3,
    gap_open: int = -5,
    gap_ext: int = -1,
    band_w: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
