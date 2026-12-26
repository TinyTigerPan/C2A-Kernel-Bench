import torch

def paged_cascade_shared_prefix(
    q: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    suffix_k_cache: torch.Tensor,
    suffix_v_cache: torch.Tensor,
    page_table: torch.Tensor,
    suffix_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
