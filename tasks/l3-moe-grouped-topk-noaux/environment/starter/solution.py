import torch

def moe_grouped_topk_noaux(
    gating_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    routed_scaling_factor: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
